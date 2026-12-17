"""Ideogram 4.6: reference tokens and positions, the training schedule, checkpoint detection, reference sizing."""

import math

import numpy as np
import pytest
import torch
from PIL import Image

import comfy.latent_formats
import utils.common
from models import ideogram4, ideogram46
from test.test_comfy_equivalence import bare_pipeline, tiny_ideogram46


def pipeline(**model_config):
    model = tiny_ideogram46()
    pipe = bare_pipeline(ideogram46.Ideogram46Pipeline, model, model_config)
    return pipe


@pytest.mark.parametrize('size', [(6, 8), (5, 7), (2, 2), (1, 3)])
def test_ref_to_tokens_is_comfyuis(size):
    model = tiny_ideogram46()
    ref = torch.randn(1, 128, *size)
    tokens, grid = ideogram4.ref_to_tokens(ref[0])
    expected, rh, rw = model._ref_to_tokens(ref)
    assert grid == (rh, rw)
    assert torch.equal(tokens, expected[0])


def test_reference_positions_follow_each_other_from_the_text():
    positions = ideogram4.reference_position_ids([(2, 3), (4, 1)], start=10)
    first, second = positions[:6], positions[6:]
    assert positions.shape == (10, 3)
    # (t, h, w) all carry the grid's start, as ComfyUI's _grid_position_ids adds its offset
    assert first[:, 0].eq(10).all() and first[:, 1].tolist() == [10, 10, 10, 11, 11, 11] and first[:, 2].tolist() == [10, 11, 12] * 2
    # the second grid starts one past the extent (the longer side) of the first
    assert second[0].tolist() == [14, 14, 14] and second[:, 1].tolist() == [14, 15, 16, 17]


def test_sigmas_are_comfyuis_ideogram4_scheduler():
    from tools.ideogram46_magic_prompt import magic_prompt_node
    magic_prompt_node()
    import comfy_extras.nodes_ideogram4 as nodes
    for steps, width, height in [(12, 1024, 1024), (12, 640, 1536), (20, 512, 512), (1, 1024, 1024)]:
        actual = ideogram46.ideogram46_sigmas(steps, width, height)
        expected = nodes.ideogram4_sigmas(steps, width, height, 1.25, 2.25, 0.25)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
        assert actual[0] > actual[1] > 0 or steps == 1 and actual[-1] == 0


def test_the_default_timesteps_follow_the_sampling_schedule():
    pipe = pipeline()
    torch.manual_seed(0)
    t = pipe.sample_timesteps(20000, 64, 64, torch.device('cpu'))
    # sigma = sigmoid(mean + std * z), mean = mu + alpha * ln(pixels / 512^2) = 1.25 + 0.25 * ln(4) at 1024 x 1024
    mean = 1.25 + 0.25 * math.log(4)
    logit = torch.logit(t.double())
    assert abs(logit.mean().item() - mean) < 0.06
    assert abs(logit.std().item() - 2.25) < 0.06
    assert t.min() >= ideogram46.SIGMA_MIN and t.max() <= ideogram46.SIGMA_MAX
    # a quantile is the median of the draw at 0.5, and ordered
    quantiles = [pipe.sample_timesteps(1, 64, 64, torch.device('cpu'), q).item() for q in (0.1, 0.5, 0.9)]
    assert quantiles[0] < quantiles[1] < quantiles[2]
    assert quantiles[1] == pytest.approx(1 / (1 + math.exp(-mean)), rel=1e-5)


def test_the_schedule_numbers_and_the_other_methods_can_be_chosen():
    shifted = pipeline(schedule_mu=3.0, schedule_std=0.5)
    t = shifted.sample_timesteps(1, 32, 32, torch.device('cpu'), 0.5).item()
    assert t == pytest.approx(1 / (1 + math.exp(-(3.0 + 0.25 * math.log(1)))), rel=1e-5)
    uniform = pipeline(timestep_sample_method='uniform')
    assert 0 <= uniform.sample_timesteps(4, 32, 32, torch.device('cpu')).min()


def test_config_checks_and_warnings(capsys):
    config = lambda **kw: {'model': kw}
    with pytest.raises(ValueError, match='timestep_sample_method'):
        ideogram46.Ideogram46Pipeline(config(timestep_sample_method='cosine'))
    with pytest.raises(ValueError, match='schedule_mu must be a number'):
        ideogram46.Ideogram46Pipeline(config(schedule_mu='x'))
    with pytest.raises(ValueError, match='sample_reference_images'):
        ideogram46.Ideogram46Pipeline(config(sample_reference_images='a.png'))
    utils.common._warned.clear()
    with pytest.raises(Exception):
        # shift is ignored with the default method, and says so (the pipeline cannot finish without ComfyUI files)
        ideogram46.Ideogram46Pipeline(config(shift=3, text_encoders=[]))
    assert 'shift is ignored' in capsys.readouterr().out
    utils.common._warned.clear()
    with pytest.raises(Exception):
        ideogram46.Ideogram46Pipeline(config(timestep_sample_method='logit_normal', schedule_std=1.0, text_encoders=[]))
    assert 'schedule_std is ignored' in capsys.readouterr().out


def test_each_pipeline_refuses_the_other_ones_checkpoint():
    four = bare_pipeline(ideogram4.Ideogram4Pipeline, None)
    six = bare_pipeline(ideogram46.Ideogram46Pipeline, None)
    v4 = {'layers.0.attention.qkv.weight': [1]}
    v46 = {**v4, 'ref_latent_proj.weight': [1], 'reference_latent_indicator.weight': [1]}
    assert four.unsupported_checkpoint(v4, {}) is None and six.unsupported_checkpoint(v46, {}) is None
    assert "type = 'ideogram46'" in four.unsupported_checkpoint(v46, {})
    assert "type = 'ideogram4'" in six.unsupported_checkpoint(v4, {})


@pytest.mark.parametrize('cls, names, refused', [
    (ideogram4.Ideogram4Pipeline, ['layers.0.x', 'ref_latent_proj.weight'], "type = 'ideogram46'"),
    (ideogram46.Ideogram46Pipeline, ['layers.0.x'], "type = 'ideogram4'"),
])
def test_creating_a_pipeline_refuses_the_other_ones_checkpoint_before_anything_is_cached(tmp_path, monkeypatch, cls, names, refused):
    from models.base import ComfyPipeline
    from test.test_comfy_equivalence import write_checkpoint_header

    def base_init(self, config):
        self.config = config
        self.model_config = config['model']
    monkeypatch.setattr(ComfyPipeline, '__init__', base_init)
    path = write_checkpoint_header(tmp_path / 'model.safetensors', names)
    with pytest.raises(NotImplementedError, match=refused):
        cls({'model': {'diffusion_model': path}})


def write_unprefixed_header(path, names):
    """A diffusion-model-only file as ideogram-ai/Ideogram-4.6-dev-Comfy ships it: the names have no prefix at all."""
    import safetensors.torch
    safetensors.torch.save_file({name: torch.zeros(1) for name in names}, str(path))
    return str(path)


@pytest.mark.parametrize('cls, names', [
    (ideogram46.Ideogram46Pipeline, ['ref_latent_proj.weight', 'reference_latent_indicator.weight']),
    (ideogram4.Ideogram4Pipeline, []),
])
def test_a_checkpoint_without_the_model_prefix_is_read_whole(tmp_path, monkeypatch, cls, names):
    from models.base import ComfyPipeline, read_diffusion_model_header

    def base_init(self, config):
        self.config = config
        self.model_config = config['model']
    monkeypatch.setattr(ComfyPipeline, '__init__', base_init)
    all_names = [*names, *(f'layers.{i}.attn.weight' for i in range(8)), 'final_layer.linear.weight']
    path = write_unprefixed_header(tmp_path / 'model.safetensors', all_names)
    shapes, _ = read_diffusion_model_header(path)
    assert set(shapes) == set(all_names)
    cls({'model': {'diffusion_model': path}})


def test_an_unprefixed_ideogram_4_checkpoint_is_still_refused_by_type_46(tmp_path, monkeypatch):
    from models.base import ComfyPipeline

    def base_init(self, config):
        self.config = config
        self.model_config = config['model']
    monkeypatch.setattr(ComfyPipeline, '__init__', base_init)
    path = write_unprefixed_header(tmp_path / 'model.safetensors', [f'layers.{i}.attn.weight' for i in range(8)])
    with pytest.raises(NotImplementedError, match="type = 'ideogram4'"):
        ideogram46.Ideogram46Pipeline({'model': {'diffusion_model': path}})


def test_the_text_of_a_sample_with_references_loses_its_generation_prompt():
    pipe = pipeline()
    embeds = [torch.arange(7.0).view(7, 1).expand(7, 24), torch.arange(5.0).view(5, 1).expand(5, 24)]
    masks = [torch.ones(7, dtype=torch.int64), torch.ones(5, dtype=torch.int64)]
    inputs = {'text_embeds_0': embeds, 'attention_mask_0': masks}
    text, mask = pipe.get_conds({**inputs, 'control_latents': [torch.zeros(128, 2, 2)] * 2})
    assert text.shape == (2, 4, 24) and mask.sum(1).tolist() == [4, 2]
    assert text[0, :, 0].tolist() == [0.0, 1.0, 2.0, 3.0] and text[1, :2, 0].tolist() == [0.0, 1.0] and text[1, 2:].eq(0).all()
    # a batch without references keeps the whole text
    text, mask = pipe.get_conds(inputs)
    assert text.shape == (2, 7, 24) and mask.sum(1).tolist() == [7, 5]


def test_padded_text_of_an_on_the_fly_batch_is_cut_at_its_real_length():
    embeds = torch.arange(24.0).view(2, 12, 1).expand(2, 12, 3)
    mask = torch.zeros(2, 12, dtype=torch.int64)
    mask[0, :10] = 1
    mask[1, :6] = 1
    kept, masks = ideogram46.drop_assistant_tokens(embeds, mask)
    assert [k.shape[0] for k in kept] == [7, 3] and [m.sum().item() for m in masks] == [7, 3]
    assert torch.equal(kept[0], embeds[0, :7])
    # a text of 3 tokens or fewer is left alone
    kept, _ = ideogram46.drop_assistant_tokens([torch.zeros(3, 2)], [torch.ones(3, dtype=torch.int64)])
    assert kept[0].shape[0] == 3


def test_reference_inputs_pad_to_the_longest_sample():
    pipe = pipeline()
    sizes = [[(6, 8), (2, 4)], [(4, 4), (2, 2)]]
    inputs = {
        'control_latents': [torch.randn(128, *s[0]) for s in sizes],
        'control_latents_2': [torch.randn(128, *s[1]) for s in sizes],
    }
    tokens, grids = pipe.reference_inputs(inputs, 2, torch.device('cpu'))
    assert grids.tolist() == [[[3, 4], [1, 2]], [[2, 2], [1, 1]]]
    assert tokens.shape == (2, 14, 512)
    assert tokens[1, 5:].eq(0).all() and tokens[1, :5].abs().sum() > 0
    assert pipe.reference_inputs({}, 2, torch.device('cpu')) == ()


def write_image(path, width, height, seed=0):
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 255, (height, width, 3), dtype=np.uint8)).save(path)


def test_the_first_reference_is_cropped_to_the_bucket_and_the_others_scaled_to_its_area(tmp_path):
    write_image(tmp_path / 'a.png', 200, 120)
    write_image(tmp_path / 'b.png', 300, 100)
    pre = ideogram46.ImagePreprocess({}, support_video=False, round_height=32, round_width=32)
    bucket = (128, 96, 1)
    first = pre.preprocess_control(tmp_path / 'a.png', bucket, 0)
    assert first.shape == (3, 96, 128)
    second = pre.preprocess_control(tmp_path / 'b.png', bucket, 1)
    # the area of the bucket (12288) at the aspect 3:1, sides floored to 32: 192 x 64 is 12288, 96 x 32 scaled
    assert second.shape[0] == 3 and second.shape[1] % 32 == 0 and second.shape[2] % 32 == 0
    assert second.shape[1] * second.shape[2] <= 128 * 96
    assert second.min() >= 0 and second.max() <= 1
    assert second.shape[2] / second.shape[1] >= 2.9


def test_scale_to_area_leaves_a_fitting_image_alone():
    image = torch.rand(1, 3, 64, 96)
    assert ideogram46.scale_to_area(image, 64 * 96) is image
    assert ideogram46.scale_to_area(image, 32 * 32).shape == (1, 3, 32, 32)
    assert ideogram46.scale_to_area(image, 4 * 64 * 96).shape == (1, 3, 128, 192)
    assert ideogram46.scale_to_area(image, 1).shape == (1, 3, 32, 32)


def test_the_pipeline_declares_what_the_dataset_reads():
    pipe = ideogram46.Ideogram46Pipeline
    assert pipe.max_control_images == ideogram46.MAX_REFERENCES == 9
    assert pipe.control_sizing == 'own_size' and pipe.pixels_round_to_multiple == 32
    assert pipe.vae_latent_keys[:3] == ('latents', 'control_latents', 'control_latents_2')
    assert 'ref_latent_proj' in pipe.keep_in_high_precision and 'ref_latent_proj' not in ideogram4.Ideogram4Pipeline.keep_in_high_precision
    assert pipe.takes_references and not ideogram4.Ideogram4Pipeline.takes_references
    # the boxes of a JSON caption are rewritten for each bucket as for Ideogram 4
    assert pipe.layout_caption_format == ideogram4.Ideogram4Pipeline.layout_caption_format == 'ideogram4'


class StubVAE:
    """ComfyUI's Flux.2 VAE as far as the pipeline sees it: [B, H, W, 3] pixels -> [B, 128, H/16, W/16]."""

    def __init__(self):
        self.batch_sizes = []

    def encode(self, pixels):
        self.batch_sizes.append(pixels.shape[0])
        b, h, w, _ = pixels.shape
        return pixels.mean(dim=(1, 2, 3)).view(b, 1, 1, 1) + torch.zeros(b, 128, h // 16, w // 16)


def _cpu_to(original):
    # The pipeline moves pixels to 'cuda'; the tests run on CPU.
    def to(self, *args, **kwargs):
        args = tuple('cpu' if a == 'cuda' else a for a in args)
        if kwargs.get('device') == 'cuda':
            kwargs['device'] = 'cpu'
        return original(self, *args, **kwargs)
    return to


def test_the_vae_encodes_the_references_at_their_own_sizes_with_ideograms_statistics(monkeypatch):
    monkeypatch.setattr(torch.Tensor, 'to', _cpu_to(torch.Tensor.to))
    pipe = pipeline()
    pipe.latent_format = comfy.latent_formats.Ideogram46()
    images = torch.rand(3, 3, 64, 96)
    samples = [[images[i], torch.rand(3, 32, 64)] for i in range(3)]
    result = pipe.get_call_vae_fn(StubVAE())(images, samples)
    assert result['latents'].shape == (3, 128, 4, 6)
    assert [c.shape for c in result['control_latents']] == [(128, 4, 6)] * 3
    assert [c.shape for c in result['control_latents_2']] == [(128, 2, 4)] * 3
    # the statistics are Ideogram 4.6's, not Flux.2's (which leave a latent as it is)
    raw = StubVAE().encode(images[:1].movedim(1, -1))
    expected = pipe.latent_format.process_in(raw)
    assert not torch.equal(expected, raw)
    torch.testing.assert_close(result['latents'][:1], expected)
    assert 'control_latents' not in pipe.get_call_vae_fn(StubVAE())(images)
    # one reference per sample as a batch tensor
    assert pipe.get_call_vae_fn(StubVAE())(images, images.flip(0))['control_latents'][0].shape == (128, 4, 6)


def test_the_pipeline_uses_ideograms_latent_format(tmp_path, monkeypatch):
    from models.base import ComfyPipeline
    from test.test_comfy_equivalence import write_checkpoint_header

    def base_init(self, config):
        self.config, self.model_config = config, config['model']
    monkeypatch.setattr(ComfyPipeline, '__init__', base_init)
    path = write_checkpoint_header(tmp_path / 'model.safetensors', ['layers.0.x', 'ref_latent_proj.weight'])
    six = ideogram46.Ideogram46Pipeline({'model': {'diffusion_model': path}})
    assert type(six.latent_format) is comfy.latent_formats.Ideogram46
    four_path = write_checkpoint_header(tmp_path / 'four.safetensors', ['layers.0.x'])
    four = ideogram4.Ideogram4Pipeline({'model': {'diffusion_model': four_path}})
    assert type(four.latent_format) is comfy.latent_formats.Flux2


def test_prepare_inputs_with_references():
    pipe = pipeline()
    torch.manual_seed(0)
    inputs = {
        'latents': torch.randn(2, 128, 4, 6),
        'mask': None,
        'text_embeds_0': [torch.randn(9, 24), torch.randn(6, 24)],
        'attention_mask_0': [torch.ones(9, dtype=torch.int64), torch.ones(6, dtype=torch.int64)],
        'control_latents': [torch.randn(128, 4, 6), torch.randn(128, 4, 6)],
        'control_latents_2': [torch.randn(128, 2, 4), torch.randn(128, 6, 2)],
    }
    (noisy, t, text, mask, tokens, grids), (target, label_mask) = pipe.prepare_inputs(inputs)
    assert noisy.shape == target.shape == (2, 128, 4, 6) and label_mask is None
    assert t.shape == (2,) and (t > 0).all() and (t < 1).all()
    assert text.shape == (2, 6, 24) and mask.sum(1).tolist() == [6, 3]
    assert grids.tolist() == [[[2, 3], [1, 2]], [[2, 3], [3, 1]]]
    assert tokens.shape == (2, 9, 512)
    # without references the batch has no reference inputs
    plain = {k: v for k, v in inputs.items() if not k.startswith('control')}
    model_inputs, _ = pipe.prepare_inputs(plain)
    assert len(model_inputs) == 4 and model_inputs[2].shape == (2, 9, 24)


def tiny_batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    latents = torch.randn(2, 128, 4, 6, generator=g)
    t = torch.tensor([0.3, 0.8])
    text = torch.randn(2, 6, 24, generator=g)
    mask = torch.ones(2, 6, dtype=torch.bool)
    mask[1, 4:] = False
    text[~mask] = 0
    ref_tokens = torch.randn(2, 9, 512, generator=g)
    ref_tokens[1, 5:] = 0
    grids = torch.tensor([[[2, 3], [1, 2]], [[2, 2], [1, 1]]])
    target = torch.randn(2, 128, 4, 6, generator=g)
    return (latents, t, text, mask, ref_tokens, grids), (target, torch.empty(0))


def plain_batch(seed=1):
    """A text-to-image micro batch: the inputs have no reference tokens and no grids."""
    (latents, t, text, mask, _, _), label = tiny_batch(seed)
    return (latents, t, text, mask), label


LR = 0.1


def _expected_weights(mixed=False):
    model = tiny_ideogram46()
    pipe = bare_pipeline(ideogram46.Ideogram46Pipeline, model)
    layers = pipe.to_layers()
    batches = [tiny_batch(), plain_batch()] if mixed else [tiny_batch()]
    for inputs, label in batches:
        out = inputs
        for layer in layers:
            out = layer(out)
        (pipe.get_loss_fn()(out, label) / len(batches)).backward()
    return {name: (p - LR * p.grad if p.grad is not None else p).detach() for name, p in model.named_parameters()}


def _engine_worker(rank, world_size, num_stages, init_file, out_dir, mixed=False):
    import json
    import os
    import deepspeed
    import comfy.model_management
    os.environ['LOCAL_RANK'] = str(rank)
    comfy.model_management.in_training = True
    deepspeed.init_distributed('gloo', auto_mpi_discovery=False, init_method=f'file://{init_file}',
                               rank=rank, world_size=world_size, verbose=False)
    from utils.patches import apply_patches
    from utils.pipeline import ManualPipelineModule
    apply_patches()
    import sys
    import comfy.ldm.modules.attention as attention
    for module in list(sys.modules.values()):
        for name in ('optimized_attention', 'optimized_attention_masked'):
            if getattr(module, name, None) is attention.attention_sub_quad:
                setattr(module, name, attention.attention_pytorch)
    model = tiny_ideogram46()
    pipe = bare_pipeline(ideogram46.Ideogram46Pipeline, model)
    layers = pipe.to_layers()
    module = ManualPipelineModule(layers=layers, num_stages=num_stages, partition_method='uniform',
                                  manual_partition_split=[len(layers) / num_stages], loss_fn=pipe.get_loss_fn(), dynamic_shape=True)
    params = [p for p in module.parameters() if p.requires_grad]
    engine, *_ = deepspeed.initialize(
        model=module, model_parameters=params, optimizer=torch.optim.SGD(params, lr=LR),
        config={'train_micro_batch_size_per_gpu': 2, 'gradient_accumulation_steps': 2 if mixed else 1,
                'gradient_clipping': 0.0, 'steps_per_print': 10**9})
    engine._support_torch_style_backward = True
    from utils.dataset import split_batch
    batches = [tiny_batch(), plain_batch()] if mixed else [tiny_batch()]
    engine.train_batch(iter([micro for batch in batches for micro in split_batch(batch, 1)]))
    if engine.grid.get_data_parallel_rank() == 0:
        weights = {name: p.detach().tolist() for name, p in module.named_parameters()}
        with open(f'{out_dir}/{rank}.json', 'w') as f:
            json.dump({'weights': weights}, f)


@pytest.mark.parametrize('world_size, num_stages, mixed', [(2, 2, False), (2, 1, False), (2, 2, True), (2, 1, True)],
                         ids=['pp2', 'dp2', 'pp2-edit-and-text-to-image', 'dp2-edit-and-text-to-image'])
def test_a_training_step_through_the_pipeline_engine(world_size, num_stages, mixed, tmp_path):
    """The layers split over pipeline stages pass the references, their grids and the bool mask from stage to stage and
    step as one process does; with data parallelism every rank steps on the same gradient. `mixed`: one step of two micro
    batches, an edit one (references) and a text-to-image one (none), as a run with both kinds of directories has."""
    import json
    import torch.multiprocessing as mp
    mp.spawn(_engine_worker, args=(world_size, num_stages, str(tmp_path / 'init'), str(tmp_path), mixed), nprocs=world_size)
    expected = _expected_weights(mixed)
    model = tiny_ideogram46()
    layers = bare_pipeline(ideogram46.Ideogram46Pipeline, model).to_layers()
    names = {}
    for i, layer in enumerate(layers):
        for name, p in layer.named_parameters():
            for model_name, q in model.named_parameters():
                if q is p:
                    names[f'{i}.{name}'] = model_name
    trained = {}
    for path in tmp_path.glob('*.json'):
        trained.update(json.loads(path.read_text())['weights'])
    assert trained
    covered = set()
    for name, value in trained.items():
        model_name = names[name]
        covered.add(model_name)
        torch.testing.assert_close(torch.tensor(value), expected[model_name], atol=2e-5, rtol=1e-4, msg=model_name)
    assert covered == set(expected), sorted(set(expected) - covered)[:5]


def test_the_example_configs_are_accepted(monkeypatch):
    import pathlib
    import re
    import toml
    import models.base
    examples = pathlib.Path(__file__).resolve().parent.parent / 'examples'

    def base_init(self, config):
        self.config, self.model_config = config, config['model']

    monkeypatch.setattr(models.base.ComfyPipeline, '__init__', base_init)
    monkeypatch.setattr(models.ideogram4.Ideogram4Pipeline, 'refuse_unsupported_checkpoint', lambda self: None)
    config = toml.load(examples / 'ideogram46.toml')
    pipe = ideogram46.Ideogram46Pipeline(config)
    assert config['model']['type'] == 'ideogram46'
    # the edit directory of the dataset example is commented out: with it switched on, the dataset must accept it
    text = (examples / 'ideogram46_dataset.toml').read_text()
    dataset = toml.loads(re.sub(r'^#(\[\[directory\]\]|path |control_path\w* )', r'\1', text, flags=re.M))
    edit = dataset['directory'][1]
    extras = [key for key in edit if re.fullmatch(r'control_path_\d+', key)]
    assert 'control_path' in edit and 1 + len(extras) <= pipe.max_control_images
    pipe.model_specific_dataset_config_validation(dataset)


def test_the_dataset_gives_the_first_reference_the_bucket_and_the_others_their_own_shape(tmp_path, monkeypatch):
    import utils.dataset as dataset_util
    from test.test_control_references import ReferenceModel, make_controls
    from test.test_text_encoding_on_the_fly import CAPTIONS, batches, dataset_config, make_images

    class Model(ReferenceModel):
        pixels_round_to_multiple = 32

        def get_preprocess_media_file_fn(self):
            return ideogram46.ImagePreprocess({}, support_video=False, round_height=32, round_width=32)

    monkeypatch.setattr(dataset_util, 'NUM_PROC', 1)
    images = make_images(tmp_path / 'images', CAPTIONS[:3])
    first = make_controls(tmp_path / 'ref1', 3, (96, 64))
    second = make_controls(tmp_path / 'ref2', 3, (200, 100))
    config = dataset_config(images, control_path=str(first), control_path_2=str(second))
    config['directory'][0]['size_buckets'] = [[64, 64, 1]]
    result, _ = batches(Model(), config)
    batch = result[0]
    # the first reference is the bucket (64 x 64), the second has the bucket's area at its own aspect ratio, sides a multiple of 32
    assert batch['control_latents'].shape == (3, 1, 64, 64)
    assert batch['control_latents_2'].shape == (3, 1, 32, 64)


class ScriptedClip:
    """Stands in for the Qwen3-VL clip: decode() answers with the next scripted text; the prompts it was given are kept."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def tokenize(self, text, images=None, system_prompt=None, min_length=1):
        self.calls.append({'text': text, 'images': images, 'system': system_prompt})
        return text

    def generate(self, tokens, **kwargs):
        self.calls[-1]['seed'] = kwargs['seed']
        return tokens

    def decode(self, tokens):
        return self.answers.pop(0)


def magic_options(**overrides):
    import argparse
    return argparse.Namespace(**{'max_length': 64, 'temperature': 0.7, 'top_k': 20, 'top_p': 0.8, **overrides})


def write_magic_inputs(tmp_path, names=('a', 'b')):
    prompts = tmp_path / 'prompts'
    prompts.mkdir()
    for name in names:
        (prompts / f'{name}.txt').write_text(f'make {name} red\n')
    return prompts


def make_png_folder(path, names, size):
    from PIL import Image
    path.mkdir()
    for name in names:
        Image.new('RGB', size, (10, 20, 30)).save(path / f'{name}.png')
    return path


EDIT_ANSWER = ('Sure: {"instruction_caption": {"high_level_instruction": "x", "content_change_instructions": '
               '[{"type": "obj", "desc": "red", "bbox": [0, 0, 1, 1]}], "target_canvas": "ignored", "other": 1}}')


def test_the_magic_prompt_tool_writes_an_edit_caption_for_each_prompt(tmp_path):
    import json
    from tools import ideogram46_magic_prompt as tool
    prompts = write_magic_inputs(tmp_path)
    control = make_png_folder(tmp_path / 'control', ['a', 'b'], (96, 64))
    rows = tool.plan(prompts, None, [control])
    clip = ScriptedClip([EDIT_ANSWER, EDIT_ANSWER])
    written, skipped, failed = tool.run(clip, rows, tmp_path / 'out', 5, magic_options())
    assert (written, skipped, failed) == (2, 0, [])
    caption = json.loads((tmp_path / 'out' / 'a.txt').read_text())
    # ComfyUI's node keeps only the instruction caption and, of each entry, its type and desc
    assert caption == {'instruction_caption': {'high_level_instruction': 'x', 'content_change_instructions': [{'type': 'obj', 'desc': 'red'}]}}
    assert 'make a red' in clip.calls[0]['text'] and 'image 1: 3:2' in clip.calls[0]['text']
    assert len(clip.calls[0]['images']) == 1
    # one seed per name, the same for the same run
    assert clip.calls[0]['seed'] == tool.seed_for(5, 'a') != clip.calls[1]['seed']


def test_the_magic_prompt_tool_runs_both_steps_of_text_to_image_with_the_images_aspect_ratio(tmp_path):
    import json
    from tools import ideogram46_magic_prompt as tool
    prompts = write_magic_inputs(tmp_path, ['a'])
    images = make_png_folder(tmp_path / 'images', ['a'], (192, 64))
    rows = tool.plan(prompts, images, [])
    clip = ScriptedClip(['{"prompt": "a long brief"}', '{"aspect_ratio": "3:1", "summary": "s"}'])
    assert tool.run(clip, rows, tmp_path / 'out', 0, magic_options()) == (1, 0, [])
    assert 'Aspect ratio: 3:1' in clip.calls[0]['text'] and 'Prompt: a long brief' in clip.calls[1]['text']
    assert json.loads((tmp_path / 'out' / 'a.txt').read_text()) == {'summary': 's'}


def test_the_magic_prompt_tool_skips_what_exists_and_reports_what_failed(tmp_path):
    from tools import ideogram46_magic_prompt as tool
    prompts = write_magic_inputs(tmp_path, ['a', 'b', 'c'])
    control = make_png_folder(tmp_path / 'control', ['a', 'b', 'c'], (64, 64))
    rows = tool.plan(prompts, None, [control])
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'a.txt').write_text('kept')
    clip = ScriptedClip(['no json at all', '{"instruction_caption": {"high_level_instruction": "s"}}'])
    written, skipped, failed = tool.run(clip, rows, out, 0, magic_options())
    assert (written, skipped, failed) == (1, 1, ['b'])
    # a reply with none of the caption's keys comes out as an empty caption: reported, not written
    assert tool.run(ScriptedClip(['{"instruction_caption": {"other": 1}}']), rows[1:2], out, 0, magic_options()) == (0, 0, ['b'])
    assert not (out / 'b.txt').exists()
    assert (out / 'a.txt').read_text() == 'kept' and not (out / 'b.txt').exists() and (out / 'c.txt').exists()
    assert not list(out.glob('*.tmp'))
    # --overwrite redoes the existing one
    assert tool.run(ScriptedClip([EDIT_ANSWER]), rows[:1], out, 0, magic_options(), overwrite=True)[0] == 1
    assert (out / 'a.txt').read_text() != 'kept'


def test_the_magic_prompt_tool_names_a_missing_reference(tmp_path):
    from tools import ideogram46_magic_prompt as tool
    prompts = write_magic_inputs(tmp_path, ['a', 'b'])
    control = make_png_folder(tmp_path / 'control', ['a'], (64, 64))
    with pytest.raises(ValueError, match='no reference image b in'):
        tool.plan(prompts, None, [control])
    with pytest.raises(ValueError, match='has no .txt prompts'):
        tool.plan(tmp_path / 'control', None, [])


def sampling_pipeline(monkeypatch, tmp_path, sizes, **model_config):
    """A pipeline that samples on the CPU with stand-ins for the VAE and the model; `seen` collects what the model is given."""
    import types
    paths = []
    for n, (height, width) in enumerate(sizes):
        paths.append(str(tmp_path / f'ref{n}.png'))
        Image.fromarray(np.random.default_rng(n).integers(0, 256, (height, width, 3), dtype=np.uint8)).save(paths[-1])
    pipe = pipeline(sample_reference_images=paths, sample_steps=2, **model_config)
    pipe.sample_device = 'cpu'
    pipe.vae = types.SimpleNamespace(load_model_if_needed=lambda: None)
    pipe.vae_encode = lambda img, vae=None: torch.zeros(1, 128, img.shape[-2] // 16, img.shape[-1] // 16)
    pipe.vae_decode = lambda latents: latents
    pipe.conds = (torch.zeros(1, 5, 24), torch.ones(1, 5, dtype=torch.bool))
    pipe.sample_cfg = 1
    seen = []
    pipe.pipeline_model = lambda inputs: seen.append(inputs) or torch.zeros_like(inputs[0])
    monkeypatch.setattr(comfy.model_management, 'unload_all_models', lambda: None)
    return pipe, seen


def test_sampling_an_edit_gives_the_first_reference_the_size_of_the_output(monkeypatch, tmp_path):
    # 720 x 1100 pixels (H x W): the output is 704 x 1088 and so is the reference, as in training (the area-scaled
    # reference would come out a 32 step smaller)
    pipe, seen = sampling_pipeline(monkeypatch, tmp_path, [(720, 1100), (640, 1536)])
    img = pipe.sample(seed=0)
    assert img.shape == (1, 128, 44, 68)
    assert len(seen) == 2
    x, t, text, mask, tokens, grids = seen[0]
    area_grid = ideogram46.scale_to_area(torch.zeros(1, 3, 640, 1536), 704 * 1088).shape[-2:]
    second = (area_grid[0] // 32, area_grid[1] // 32)
    assert grids.tolist() == [[[22, 34], list(second)]]
    assert tokens.shape == (1, 22 * 34 + second[0] * second[1], 512)


def test_sampling_without_references_floors_the_size(monkeypatch, tmp_path):
    pipe, seen = sampling_pipeline(monkeypatch, tmp_path, [])
    pipe.model_config['sample_reference_images'] = []
    assert pipe.sample(w=1000, h=520, seed=0).shape == (1, 128, 32, 62)
    assert len(seen[0]) == 4


def test_the_conds_of_an_edit_sample_lose_the_generation_prompt(monkeypatch, tmp_path):
    from models.base import ComfyPipeline
    pipe, _ = sampling_pipeline(monkeypatch, tmp_path, [(64, 64)])

    def prepare(self, prompt, negative_prompt='', cfg=1):
        self.conds = (torch.zeros(1, 9, 24), torch.ones(1, 9, dtype=torch.long))
        self.unconds = (torch.zeros(1, 7, 24), torch.ones(1, 7, dtype=torch.long))
        self.sample_cfg = cfg
    monkeypatch.setattr(ComfyPipeline, 'prepare_sample_test', prepare)
    pipe.prepare_sample_test('p', 'n', cfg=3)
    assert pipe.conds[0].shape[1] == 6 and pipe.unconds[0].shape[1] == 4 and pipe.conds[1].shape[1] == 6
    # without references the text stays whole
    pipe.model_config['sample_reference_images'] = []
    pipe.prepare_sample_test('p', 'n', cfg=1)
    assert pipe.conds[0].shape[1] == 9


def test_a_sample_with_too_many_reference_tokens_warns(capsys):
    utils.common._warned.clear()
    pipe = pipeline()
    big = {'control_latents': [torch.zeros(128, 2 * 80, 2 * 80)], 'control_latents_2': [torch.zeros(128, 2 * 80, 2 * 80)],
           'control_latents_3': [torch.zeros(128, 2 * 80, 2 * 80)],
           'control_latents_4': [torch.zeros(128, 2 * 80, 2 * 80)]}
    pipe.reference_inputs(big, 1, torch.device('cpu'))
    assert f'{4 * 80 * 80} reference tokens' in capsys.readouterr().out
    utils.common._warned.clear()
    pipe.reference_inputs({'control_latents': [torch.zeros(128, 8, 8)]}, 1, torch.device('cpu'))
    assert 'reference tokens' not in capsys.readouterr().out


def named_parameters_of(pipe):
    params = []
    for name, p in pipe.diffusion_model.named_parameters():
        p.original_name = name
        p.requires_grad_(True)
        params.append(p)
    return params


def test_per_component_learning_rates_group_the_parameters_by_name(monkeypatch):
    monkeypatch.setattr(ideogram4, 'is_main_process', lambda: True)
    pipe = pipeline(blocks_lr=1e-5, head_lr=2e-5, reference_lr=3e-5, patch_embed_lr=0)
    pipe.config['optimizer'] = {'lr': 1e-3}
    params = named_parameters_of(pipe)
    groups = pipe.get_param_groups(params)
    by_lr = {}
    for g in groups:
        by_lr.setdefault(g['lr'], set()).update(p.original_name.split('.')[0] for p in g['params'])
    assert by_lr[1e-5] == {'layers'}
    assert by_lr[2e-5] == {'final_layer'}
    assert by_lr[3e-5] == {'ref_latent_proj', 'reference_latent_indicator'}
    # what no key names stays at the optimizer's learning rate; text_projection_lr was not set, so it stays there too
    assert {'t_embedding', 'adaln_proj', 'embed_image_indicator', 'llm_cond_proj'} <= by_lr[1e-3]
    assert not any(p.requires_grad for p in params if p.original_name.startswith('input_proj'))
    assert all(p.requires_grad for p in params if p.original_name.startswith('layers'))
    # no key: the base class's single group
    plain = pipeline()
    plain.config['optimizer'] = {'lr': 1e-3}
    assert len(plain.get_param_groups(named_parameters_of(plain))) == 1


def test_per_component_learning_rates_of_an_adapter_run(monkeypatch):
    monkeypatch.setattr(ideogram4, 'is_main_process', lambda: True)
    # an adapter's parameters are named after the layer they wrap
    pipe = pipeline(blocks_lr=5e-5, head_lr=1e-4)
    pipe.config['optimizer'] = {'lr': 1e-3}
    lora = [torch.nn.Parameter(torch.zeros(2)) for _ in range(2)]
    lora[0].original_name = 'base_model.model.layers.3.attention.qkv.lora_A.default.weight'
    lora[1].original_name = 'base_model.model.layers.4.attention.qkv.lora_B.default.weight'
    groups = pipe.get_param_groups(lora)
    assert [(g['lr'], len(g['params'])) for g in groups] == [(5e-5, 2)]


def test_learning_rate_keys_are_checked_and_the_ones_that_do_not_apply_warn(tmp_path, monkeypatch, capsys):
    from models.base import ComfyPipeline
    from test.test_comfy_equivalence import write_checkpoint_header

    def base_init(self, config):
        self.config, self.model_config = config, config['model']
    monkeypatch.setattr(ComfyPipeline, '__init__', base_init)
    six = write_checkpoint_header(tmp_path / 'six.safetensors', ['layers.0.x', 'ref_latent_proj.weight'])
    four = write_checkpoint_header(tmp_path / 'four.safetensors', ['layers.0.x'])
    utils.common._warned.clear()
    ideogram46.Ideogram46Pipeline({'model': {'diffusion_model': six, 'head_lr': 1e-5, 'reference_lr': 1e-5, 'blocks_lr': 1e-5}, 'adapter': {}})
    out = capsys.readouterr().out
    assert 'reference_lr, head_lr are ignored' in out and 'blocks_lr' not in out.split('are ignored')[0]
    utils.common._warned.clear()
    ideogram4.Ideogram4Pipeline({'model': {'diffusion_model': four, 'reference_lr': 1e-5}})
    assert 'reference_lr is ignored' in capsys.readouterr().out
    with pytest.raises(ValueError, match='blocks_lr must be a learning rate'):
        ideogram46.Ideogram46Pipeline({'model': {'diffusion_model': six, 'blocks_lr': -1}})


def test_the_magic_prompt_tool_reads_a_transparent_reference_as_the_dataset_does(tmp_path):
    from tools import ideogram46_magic_prompt as tool
    path = tmp_path / 'cutout.png'
    Image.fromarray(np.zeros((8, 8, 4), dtype=np.uint8)).save(path)  # black, fully transparent
    image = tool.read_image(path)
    assert image.shape == (1, 8, 8, 3)
    expected = ideogram46.load_image(path).permute(0, 2, 3, 1)
    torch.testing.assert_close(image, expected)
    assert image.min() > 0.9  # composited onto white, not the black under the alpha


@pytest.mark.parametrize('adapter_type', ['lora', 'lokr'])
def test_an_adapter_goes_on_the_blocks_and_trains_through_the_references(adapter_type):
    import peft
    model = tiny_ideogram46()
    pipe = bare_pipeline(ideogram46.Ideogram46Pipeline, model)
    targets = pipe.get_target_modules(model)
    assert targets and all(name.startswith('layers.') for name in targets)
    config = (peft.LoraConfig(r=4, lora_alpha=4, target_modules=targets) if adapter_type == 'lora'
              else peft.LoKrConfig(r=4, alpha=4, target_modules=targets))
    wrapped = peft.get_peft_model(model, config)
    for name, p in model.named_parameters():
        p.original_name = name
    layers = pipe.to_layers()
    inputs, label = tiny_batch()
    out = inputs
    for layer in layers:
        out = layer(out)
    pipe.get_loss_fn()(out, label).backward()
    trained = [p for p in wrapped.parameters() if p.requires_grad]
    assert trained and all(p.grad is not None for p in trained)
    # nothing but the adapters trains: the reference path stays frozen (full fine-tuning is what trains it)
    assert not any(p.requires_grad for n, p in model.named_parameters() if 'ref_latent_proj' in n or 'reference_latent_indicator' in n)


def test_the_teacher_of_distillation_runs_the_references_and_stays_frozen():
    # [teacher] keeps a LoRA / full fine-tune of the distilled model close to what the starting model predicts
    from utils import model_teacher
    pipe = pipeline()
    student = pipe.to_layers()
    teacher = model_teacher.build_teacher(pipe, model_teacher.ModelTeacherConfig(0.5, 'none', 10, None), torch.device('cpu'))
    inputs, label = tiny_batch()
    out = inputs
    for layer in student:
        out = layer(out)
    (teacher_out,) = teacher.run(inputs)
    torch.testing.assert_close(teacher_out, out.detach())
    # the student moves, the teacher does not
    with torch.no_grad():
        for p in pipe.diffusion_model.parameters():
            p.add_(0.1)
    (still,) = teacher.run(inputs)
    torch.testing.assert_close(still, teacher_out)
    assert not any(p.requires_grad for layer in teacher.layers for p in layer.parameters())
    # the loss gets the teacher term from the label hooks' output
    loss = model_teacher.wrap_loss_fn(pipe.get_loss_fn(), teacher)
    assert callable(loss)


ADAPTER_MODULES = ('adaln_modulation', 'attention.o', 'attention.qkv', 'feed_forward.w1', 'feed_forward.w2', 'feed_forward.w3')


def test_the_training_adapter_of_ostris_merges_by_comfyuis_key_mapping():
    # ostris/ideogram_4_training_adapter: a rank 32 LoRA on layers.N.{adaln_modulation, attention.o, attention.qkv,
    # feed_forward.w1..w3} with keys diffusion_model.layers.N.<module>.lora_A/lora_B.weight, which merge_adapters
    # hands to comfy.sd.load_lora_for_models; its key map is built from the state dict like this
    import comfy.lora
    model = tiny_ideogram46()
    modules = dict(model.named_modules())
    lora, key_map = {}, {}
    for name in modules:
        if name.startswith('layers.') and name.count('.') >= 2 and name.split('.', 2)[2] in ADAPTER_MODULES:
            weight = modules[name].weight
            lora[f'diffusion_model.{name}.lora_A.weight'] = torch.randn(4, weight.shape[1])
            lora[f'diffusion_model.{name}.lora_B.weight'] = torch.randn(weight.shape[0], 4)
            key_map[f'diffusion_model.{name}'] = f'diffusion_model.{name}.weight'
    layers = len(model.layers)
    assert len(lora) == 2 * layers * len(ADAPTER_MODULES)
    loaded = comfy.lora.load_lora(lora, key_map)
    assert len(loaded) == layers * len(ADAPTER_MODULES)
    # the same keys of a state dict, as model_lora_keys_unet reads them
    state_keys = {f'diffusion_model.{k}' for k in model.state_dict()}
    assert all(target in state_keys for target in key_map.values())


def test_a_sample_without_a_reference_has_none_of_its_tokens_and_a_grid_of_zero():
    pipe = pipeline()
    inputs = {'control_latents': [torch.randn(128, 4, 6), torch.randn(128, 4, 4)],
              'control_latents_2': [torch.randn(128, 2, 4), None]}
    tokens, grids = pipe.reference_inputs(inputs, 2, torch.device('cpu'))
    assert grids.tolist() == [[[2, 3], [1, 2]], [[2, 2], [0, 0]]]
    assert tokens.shape == (2, 8, 512) and tokens[1, 4:].eq(0).all() and tokens[1, :4].abs().sum() > 0
    alone, alone_grids = pipe.reference_inputs({'control_latents': [inputs['control_latents'][1]]}, 1, torch.device('cpu'))
    torch.testing.assert_close(tokens[1, :4], alone[0])
    assert alone_grids.tolist() == [[[2, 2]]]


def test_the_vae_gives_none_for_a_reference_an_image_lacks(monkeypatch):
    monkeypatch.setattr(torch.Tensor, 'to', _cpu_to(torch.Tensor.to))
    pipe = pipeline()
    pipe.latent_format = comfy.latent_formats.Ideogram46()
    images = torch.rand(2, 3, 64, 96)
    result = pipe.get_call_vae_fn(StubVAE())(images, [[images[0], torch.rand(3, 32, 64)], [images[1], None]])
    assert result['control_latents_2'][1] is None and result['control_latents_2'][0].shape == (128, 2, 4)
    assert all(c is not None for c in result['control_latents'])


def test_an_image_without_the_second_reference_trains_as_it_would_alone():
    """Batched with an image that has two, the image with one reference gets the output it gets by itself."""
    model = tiny_ideogram46()
    pipe = bare_pipeline(ideogram46.Ideogram46Pipeline, model)
    layers = pipe.to_layers()
    (latents, t, text, mask, _, _), _ = tiny_batch()
    g = torch.Generator().manual_seed(3)
    first = [torch.randn(128, 2, 2, generator=g), torch.randn(128, 2, 2, generator=g)]
    second = [torch.randn(128, 2, 4, generator=g), None]
    tokens, grids = pipe.reference_inputs({'control_latents': first, 'control_latents_2': second}, 2, torch.device('cpu'))
    alone_tokens, alone_grids = pipe.reference_inputs({'control_latents': first[1:]}, 1, torch.device('cpu'))

    def run(inputs):
        with torch.no_grad():
            for layer in layers:
                inputs = layer(inputs)
        return inputs

    both = run((latents, t, text, mask, tokens, grids))
    single = run((latents[1:], t[1:], text[1:], mask[1:], alone_tokens, alone_grids))
    torch.testing.assert_close(both[1:], single, rtol=1e-4, atol=1e-4)
