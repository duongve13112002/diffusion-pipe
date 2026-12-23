"""[preview] (utils/preview.py): the table, the samples against the models' own samplers, and what one round of previews
does when something goes wrong. test_preview_models.py has the noise levels of every model, test_train_end_to_end.py whole
runs on one and two ranks."""

import contextlib
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp
from PIL import Image

from utils import preview, stop_signal
from test.test_preview_models import importable  # noqa: F401
from utils.preview import KEY, Previews, Sample, apply_preview_config_defaults


@pytest.fixture(autouse=True)
def single_process(monkeypatch):
    import utils.common
    monkeypatch.setattr(utils.common, 'is_main_process', lambda: True)
    monkeypatch.setattr(preview, 'is_main_process', lambda: True)


def configured(table, **config):
    config = {**config, KEY: table}
    apply_preview_config_defaults(config)
    return config.get(KEY)


def test_a_table_of_prompts_and_samples(tmp_path):
    reference = tmp_path / 'a.png'
    Image.new('RGB', (8, 8)).save(reference)
    table = configured({'every_n_steps': 500, 'prompts': ['a cat', 'a dog'], 'steps': 20, 'cfg': 3,
                        'sample': [{'prompt': 'make it red', 'reference_images': str(reference), 'steps': 8, 'width': 768}]})
    assert {k: v for k, v in table.items() if k != 'samples'} == {
        'every_n_steps': 500, 'every_n_epochs': 0, 'before_first_step': False, 'weights': 'model'}
    assert [(s.prompt, s.reference_images, s.settings) for s in table['samples']] == [
        ('a cat', (), {'steps': 20, 'cfg': 3}), ('a dog', (), {'steps': 20, 'cfg': 3}),
        ('make it red', (str(reference),), {'steps': 8, 'cfg': 3, 'width': 768})]


def test_the_average_is_sampled_when_there_is_one(capsys):
    table = {'every_n_epochs': 1, 'prompts': 'a cat'}
    assert configured(dict(table), ema_decay=0.999)['weights'] == 'ema'
    assert configured({**table, 'weights': 'both'}, ema_decay=0.999)['weights'] == 'both'
    assert 'ignored' not in capsys.readouterr().out
    assert configured({**table, 'weights': 'both'})['weights'] == 'model'
    assert "weights = 'both' is ignored: ema_decay is not set" in capsys.readouterr().out


@pytest.mark.parametrize('table, reason', [
    ({'every_n_steps': 5}, 'it has no prompts'),
    ({'prompts': ['a cat']}, 'none of every_n_steps, every_n_epochs and before_first_step is set'),
])
def test_a_table_that_asks_for_nothing_is_ignored(table, reason, capsys):
    assert configured(table) is None
    assert f'[preview] is ignored: {reason}' in capsys.readouterr().out


def test_unknown_keys_are_named_and_ignored(capsys):
    assert configured({'every_n_steps': 5, 'sampler': 'euler', 'sample': [{'prompt': 'x', 'hight': 512}]})['samples'][0].settings == {}
    out = capsys.readouterr().out
    assert '[preview] has unknown keys, which are ignored: sampler' in out
    assert '[[preview.sample]] has unknown keys, which are ignored: hight' in out


@pytest.mark.parametrize('table, message', [
    (True, r'write \[preview\]'),
    ({'sample': {'prompt': 'x'}}, 'double brackets'),
    ({'every_n_steps': 0.5}, 'every_n_steps'),
    ({'every_n_epochs': True}, 'every_n_epochs'),
    ({'before_first_step': 1}, 'before_first_step'),
    ({'prompts': [1]}, 'prompts'),
    ({'sample': [{'steps': 3}]}, 'needs a prompt'),
    ({'sample': [{'prompt': 'x', 'reference_images': 3}]}, 'reference_images'),
    ({'sample': [{'prompt': 'x', 'reference_images': ['/no/such.png']}]}, 'no such file: /no/such.png'),
    ({'weights': 'mean'}, 'weights'),
    ({'steps': 0}, 'steps'), ({'steps': 2.0}, 'steps'), ({'width': True}, 'width'), ({'seed': -1}, 'seed'),
    ({'cfg': 'high'}, 'cfg'), ({'cfg': -1.0}, 'cfg'), ({'cfg': float('nan')}, 'cfg'), ({'shift': 0}, 'shift'),
    ({'guidance': float('inf')}, 'guidance'), ({'negative_prompt': 3}, 'negative_prompt'),
])
def test_mistakes_stop_the_run(table, message):
    with pytest.raises(ValueError, match=message):
        configured({'every_n_steps': 5, 'prompts': ['x'], **table} if isinstance(table, dict) else table)


def test_no_table_changes_nothing():
    config = {'epochs': 1}
    apply_preview_config_defaults(config)
    assert config == {'epochs': 1}


@pytest.mark.parametrize('config, size', [
    ({'resolutions': [512, 1024]}, (512, 512)),
    ({'resolutions': [[768, 512]]}, (768, 512)),
    ({'resolutions': [512], 'directory': [{'path': 'a'}, {'path': 'b', 'size_buckets': [[640, 960, 1]]}]}, (640, 960)),
    ({}, (1024, 1024)),
])
def test_the_size_of_a_sample_that_names_none(config, size):
    assert preview.default_size(config) == size


class Preprocess:
    def __init__(self, support_video=False):
        self.support_video, self.round_width, self.round_height = support_video, 32, 16

    def align_frames(self, frames):
        return (frames - 1) // 4 * 4 + 1


def base_pipeline(**attributes):
    from models.base import CommonPipeline
    pipe = CommonPipeline.__new__(CommonPipeline)
    pipe.name, pipe.model_config = 'tiny', {}
    for name, value in attributes.items():
        setattr(pipe, name, value)
    return pipe


def test_sizes_and_settings_are_completed(capsys):
    samples = [Sample('a', (), {'steps': 9, 'width': 100, 'height': 100, 'guidance': 3.5}), Sample('b', (), {'frames': 9, 'seed': 4})]
    preview.complete_samples(base_pipeline(), samples, (512, 768), Preprocess())
    assert samples[0].settings == {'width': 96, 'height': 96, 'seed': 0, 'frames': 1, 'steps': 9, 'cfg': 4.0, 'shift': 3.0,
                                   'negative_prompt': ''}
    assert (samples[1]['width'], samples[1]['height'], samples[1]['frames'], samples[1]['seed']) == (512, 768, 1, 4)
    out = capsys.readouterr().out
    assert '[preview] guidance ignored: tiny has no use for it.' in out and '[preview] frames ignored: tiny makes images' in out

    video = [Sample('a', (), {'frames': 12})]
    preview.complete_samples(base_pipeline(), video, (512, 768), Preprocess(support_video=True))
    assert video[0]['frames'] == 9 and 'ignored' not in capsys.readouterr().out


def test_reference_images_for_a_model_that_takes_none_or_fewer(capsys):
    sample = Sample('a', ('1.png', '2.png'), {})
    preview.complete_samples(base_pipeline(), [sample], (512, 512), Preprocess())
    assert sample.reference_images == () and 'reference_images in [[preview.sample]] are ignored' in capsys.readouterr().out
    with pytest.raises(ValueError, match='2 reference_images; tiny takes 1'):
        preview.complete_samples(base_pipeline(max_control_images=1), [Sample('a', ('1.png', '2.png'), {})], (512, 512), Preprocess())


@pytest.mark.parametrize('video', [False, True])
def test_a_control_image_goes_through_the_datasets_preprocessing_and_to_the_text_encoder(video, monkeypatch):
    asked, captions = [], []

    class Pre(Preprocess):
        def __call__(self, spec, mask, bucket):
            asked.append((spec, mask, bucket))
            return [(torch.full((3, bucket[1], bucket[0]), 0.25), None)]

    def encode_pixels(pixels, control=None):
        out = {'latents': pixels.mean(1, keepdim=True)}
        return out if control is None else {**out, 'control_latents': control.mean(1, keepdim=True)}

    def encode_text(caption, is_video, control):
        captions.append((caption, is_video, control))
        return {'embeds': torch.full((1, 2), float(len(caption[0])))}
    monkeypatch.setattr(torch.nn.Module, 'to', lambda self, *args, **kwargs: self)
    pipe = base_pipeline(max_control_images=1)
    pipe.get_vae = pipe.get_text_encoder = lambda: torch.nn.Linear(1, 1)
    pipe.get_loader_vae_fn = lambda vae: encode_pixels
    pipe.get_text_encoders = lambda: [torch.nn.Linear(1, 1)]
    pipe.get_call_text_encoder_fn = lambda text_encoder: encode_text
    size = {'width': 64, 'height': 32}
    samples = [Sample('a cat', ('ref.png',), {**size, 'negative_prompt': 'dull'}), Sample('a big dog', (), {**size, 'frames': 9, 'cfg': 1})]
    preprocess = Pre(support_video=video)
    preview.complete_samples(pipe, samples, (512, 512), preprocess)
    preview.encode_samples(pipe, samples, preprocess)
    assert asked == [((None, 'ref.png'), None, (64, 32, 1))]
    assert captions == [(['a cat'], [False], ['ref.png']), (['dull'], [False], ['ref.png']), (['a big dog'], [video], None)]
    cond, uncond = samples[0].batches['cond'], samples[0].batches['uncond']
    assert cond['latents'].shape == ((1, 1, 1, 32, 64) if video else (1, 1, 32, 64)) and torch.equal(cond['latents'], uncond['latents'])
    assert cond['control_latents'].shape == (1, 1, 32, 64) and cond['control_latents'].eq(0.25).all()
    assert cond['embeds'].tolist() == [[5, 5]] and uncond['embeds'].tolist() == [[4, 4]]
    assert set(samples[1].batches) == {'cond'} and 'control_latents' not in samples[1].batches['cond']
    assert samples[1].batches['cond']['latents'].shape == ((1, 1, 9, 32, 64) if video else (1, 1, 32, 64))


def test_a_model_without_a_use_for_the_negative_prompt_still_gets_an_unconditional_batch(monkeypatch):
    pipe = base_pipeline(preview_unused=('negative_prompt',), get_vae=lambda: None, get_text_encoders=lambda: [])
    pipe.get_loader_vae_fn = lambda vae: lambda pixels: {'latents': pixels}
    monkeypatch.setattr(preview, '_unload_comfy', lambda model: None)
    samples = [Sample('a cat', (), {'negative_prompt': 'dull'})]
    preview.complete_samples(pipe, samples, (32, 32), Preprocess())
    preview.encode_samples(pipe, samples, Preprocess())
    assert samples[0].batches['uncond']['caption'] == ['']


# The models' own samplers.

def through(pipe):
    return lambda features, branch, step: preview.Previews._prediction(in_branch(pipe, features, branch, step))


def in_branch(pipe, features, branch, step):
    with pipe.preview_branch(branch, step):
        return pipe.pipeline_model(tuple(features))


def latents_of(pipe, sample, run=None):
    with torch.no_grad(), preview.sampling_noise_levels(pipe):
        return pipe.preview_sample(sample, run or through(pipe))


def moss_cases():
    from test.test_moss_image import SAMPLE_CASES
    return SAMPLE_CASES


@pytest.mark.parametrize('settings', moss_cases())
def test_moss_previews_are_what_its_sampler_makes(settings):
    from test import test_moss_image as moss
    pipe = moss.sampling_pipeline(moss.tiny_reference(), settings)
    # What a run trains on is not what is sampled.
    pipe.noise_sampler, pipe.distill = moss.mi.NoiseLevelSampler('logit_normal', -1.09, 1.0, 1.0, 0.1, 1.0, 0.1, 0.9), None
    texts = [moss.text_batch([5], seed=3)[0], moss.text_batch([3], seed=4)[0]]
    sample = Sample('x', settings={'width': 64, 'height': 48, 'frames': 1, **pipe.preview_settings(False), 'seed': 7})
    assert sample['steps'] == 6 and sample['shift'] == 5.0 and sample['cfg'] == pipe.sample_cfg
    sample.batches = {name: {'latents': torch.zeros(1, 128, 3, 4), 'mask': None, 'prompt_embeds': text}
                      for name, text in zip(('cond', 'uncond'), texts)}
    noise = torch.randn(1, 128, 3, 4, generator=torch.Generator().manual_seed(7))
    expected = pipe.sample(w=64, h=48, noise=noise, decode=False)
    torch.testing.assert_close(latents_of(pipe, sample), expected, rtol=1e-4, atol=1e-4)
    assert pipe.layer_state.skip_layers == frozenset() and pipe.layer_state.reference_cache is None


@pytest.mark.parametrize('cfg, references', [(1.0, False), (3.0, False), (1.0, True)])
def test_ideogram46_previews_are_what_its_sampler_makes(cfg, references, monkeypatch):
    from models.ideogram46 import CONTROL_KEYS
    from test import test_ideogram46 as ideogram
    pipe = ideogram.pipeline(sample_steps=5)
    layers = pipe.to_layers()

    def run_layers(features):
        for layer in layers:
            features = layer(features)
        return features
    pipe.pipeline_model = run_layers
    pipe.sample_device = 'cpu'
    pipe.vae = types.SimpleNamespace(load_model_if_needed=lambda: None)
    pipe.vae_decode = lambda latents: latents
    import comfy.model_management
    monkeypatch.setattr(comfy.model_management, 'unload_all_models', lambda: None)
    batches = {}
    for seed, name in enumerate(('cond', 'uncond')):
        g = torch.Generator().manual_seed(seed)
        batches[name] = {'latents': torch.zeros(1, 128, 4, 6), 'mask': None, 'text_embeds_0': [torch.randn(8 - seed, 24, generator=g)],
                         'attention_mask_0': [torch.ones(8 - seed, dtype=torch.long)]}
        if references:
            g = torch.Generator().manual_seed(9)
            batches[name].update({key: [torch.randn(128, 4, 2 * n + 2, generator=g)] for n, key in enumerate(CONTROL_KEYS[:2])})
    sample = Sample('x', settings={'width': 96, 'height': 64, 'frames': 1, **pipe.preview_settings(references), 'seed': 3})
    assert sample['steps'] == 5 and sample['cfg'] == 1.0
    sample.settings['cfg'], sample.batches = cfg, batches
    pipe.conds, pipe.unconds, pipe.sample_cfg = pipe.get_conds(batches['cond']), pipe.get_conds(batches['uncond']), cfg
    pipe.sample_reference_inputs = lambda w, h: (pipe.reference_inputs(batches['cond'], 1, 'cpu'), h, w)
    with torch.no_grad():
        expected = pipe.sample(w=96, h=64, seed=3)
    torch.testing.assert_close(latents_of(pipe, sample), expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize('references', [0, 2])
def test_beers_previews_are_what_its_sampler_makes(references, tmp_path, monkeypatch):
    from models import beers_sampling
    from test import beers_fixtures as fx
    fx.write_checkpoint(tmp_path / 'ckpt')
    pipe = fx.make_pipeline(tmp_path / 'ckpt', monkeypatch, sample_steps=3)
    layers = pipe.to_layers()
    pipe.pipeline_model = lambda features: fx.run_layers(layers, features)
    sample = Sample('a cat', settings={'width': 96, 'height': 64, 'frames': 1, **pipe.preview_settings(references > 0), 'seed': 3})
    g = torch.Generator().manual_seed(1)
    batch = {'latents': torch.zeros(1, 3, 64, 96, dtype=torch.uint8), 'mask': None, 'caption': ['a cat']}
    if references:
        from models.beers import CONTROL_KEYS
        batch.update({key: [torch.randint(0, 255, (3, 64, 64), dtype=torch.uint8, generator=g)] for key in CONTROL_KEYS[:references]})
        assert (sample['shift'], sample['cfg']) == (beers_sampling.EDIT_DEFAULTS['shift'], beers_sampling.EDIT_DEFAULTS['cfg'])
    sample.batches = {'cond': batch, 'uncond': batch}
    got = pipe.preview_decode(latents_of(pipe, sample), None)
    assert got.shape == (1, 64, 96, 3) and got.min() >= 0 and got.max() <= 1
    if not references:
        pipe.prepare_sample_test('a cat', device='cpu')
        torch.testing.assert_close(got, pipe.sample(w=96, h=64, seed=3), rtol=1e-4, atol=1e-4)
        return
    # tools/beers_inference.py is the sampler of edits.
    seen = []
    latents_of(pipe, sample, lambda features, branch, step: seen.append((branch, step)) or through(pipe)(features, branch, step))
    assert {branch for branch, _ in seen} == {'none', 'all', 'text'} and {step for _, step in seen} == {0, 1, 2}


# What the VAEs decode is what they encode.

class DiffusersVae(torch.nn.Module):
    """encode() gives the pixels' own values as latents, off by the offset and factor a pipeline has to take out."""

    def __init__(self, shift):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.config = types.SimpleNamespace(scaling_factor=0.4, shift_factor=shift)
        self.latents_mean_tensor, self.latents_std_tensor = torch.tensor(0.3), torch.tensor(1.7)
        self.dtype, self.device = torch.float32, torch.device('cpu')

    def encode(self, x):
        assert x.min() < -0.5
        return types.SimpleNamespace(latent_dist=types.SimpleNamespace(sample=lambda: x, mode=lambda: x))

    def decode(self, z):
        return types.SimpleNamespace(sample=z)


@pytest.mark.parametrize('module, cls, shift, frames', [
    ('sdxl', 'SDXLPipeline', None, 0), ('flux', 'FluxPipeline', 0.1, 0), ('sd3', 'SD3Pipeline', 0.06, 0),
    ('omnigen2', 'OmniGen2Pipeline', 0.1, 0), ('auraflow', 'AuraFlowPipeline', None, 0), ('chroma', 'ChromaPipeline', 0.1, 0),
    ('hidream', 'HiDreamPipeline', 0.1, 0), ('hunyuan_video', 'HunyuanVideoPipeline', None, 5),
    ('qwen_image', 'QwenImagePipeline', None, 1)])
def test_diffusers_vaes_decode_to_the_pixels_they_encoded(module, cls, shift, frames, importable):
    import importlib
    pipe = object.__new__(getattr(importlib.import_module(f'models.{module}'), cls))
    pipe.diffusers_pipeline, vae = None, DiffusersVae(shift)
    pixels = torch.rand(1, 3, *([frames] if frames else []), 8, 12)
    latents = pipe.get_call_vae_fn(vae)(pixels)['latents']
    torch.testing.assert_close(pipe.preview_decode(latents, vae), pixels.movedim(1, -1))


def test_wan_latents_decode_to_video_frames(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    from models.wan.vae2_1 import WanVAE_, decode_wan_latents
    torch.manual_seed(0)
    vae = WanVAE_(dim=8, z_dim=4, dim_mult=[1, 1, 1, 1], num_res_blocks=1, temperal_downsample=[False, True, True]).eval()
    scale = [torch.full((4,), 0.2, dtype=torch.float64), torch.full((4,), 0.5, dtype=torch.float64)]
    latents = torch.randn(1, 4, 2, 3, 4)
    with torch.no_grad():
        got = decode_wan_latents(latents, vae, scale)
        # The scale is [mean, 1 / std].
        expected = vae.decode(latents / 0.5 + 0.2, [0.0, 1.0])
    assert got.shape == (1, 5, 24, 32, 3)
    torch.testing.assert_close(got, (expected.movedim(1, -1) + 1) / 2)


@pytest.mark.parametrize('kind, references, frames, message', [
    ('i2v', 1, 33, None), ('i2v', 0, 33, 'one reference_images entry, the first frame'), ('i2v_v2', 1, 1, 'makes videos'),
    ('flf2v', 1, 33, 'the first and the last frame'), ('flf2v', 2, 33, None), ('t2v', 0, 1, None)])
def test_wan_animates_its_reference_images(kind, references, frames, message, monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    from models.wan.wan import WanPipeline
    pipe = object.__new__(WanPipeline)
    pipe.original_model_config_path = Path('/models/wan/config.json')
    pipe.model_type = kind
    files = tuple(f'{n}.png' for n in range(references))
    preprocess = Preprocess(support_video=True)
    sample = Sample('a cat', files, {'frames': frames} if kind != 'i2v' else {})
    with pytest.raises(ValueError, match=message) if message else contextlib.nullcontext():
        preview.complete_samples(pipe, [sample], (64, 64), preprocess)
    if message or kind == 't2v':
        return
    # An image is no control image of these models, and nothing is ignored.
    assert sample.reference_images == files and sample['frames'] == 33 and 'ignored' not in capsys.readouterr().out
    preprocess.__class__ = type('P', (Preprocess,), {'__call__': lambda self, spec, mask, bucket: [
        (torch.full((3, 1, bucket[1], bucket[0]), int(spec[1][0]) + 2.0), None)]})
    pixels, controls = pipe.preview_start_image(torch.zeros(3, 33, 64, 64), sample, preprocess)
    assert controls == () and pixels[:, 0].eq(2).all() and pixels[:, 1:-1].eq(0).all()
    assert pixels[:, -1].eq(3 if kind == 'flf2v' else 0).all()


# One round of previews.

def tiny_model():
    pipe = base_pipeline(calls=[])

    def prepare_inputs(batch, timestep_quantile=None):
        x = batch['latents'].float()
        noise = torch.randn_like(x)
        t = torch.full((1,), timestep_quantile)
        return ((1 - t) * x + t * noise, t), (noise - x, torch.empty(0))
    pipe.prepare_inputs = prepare_inputs
    pipe.preview_decode = lambda latents, vae: vae.decode(latents).movedim(1, -1)
    pipe.prepare_block_swap_inference = lambda disable_block_swap=False: pipe.calls.append('inference')
    pipe.prepare_block_swap_training = lambda: pipe.calls.append('training')
    return pipe


class Network(torch.nn.Module):
    """Knows the clean latents: they are all `want`."""

    def __init__(self, want=0.25):
        super().__init__()
        self.want = torch.nn.Parameter(torch.tensor(want))
        self.modes = []
        self.fails = None

    def forward(self, features):
        x, t = features
        self.modes.append((self.training, torch.is_grad_enabled()))
        if self.fails is not None:
            self.fails(len(self.modes))
        torch.randn(3)
        return (x - self.want) / t


class Vae(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.tiled = False
        self.seen = []
        self.fails = lambda vae: None

    def enable_tiling(self):
        self.tiled = True

    def disable_tiling(self):
        self.tiled = False

    def to(self, device):
        self.where = str(device)
        return self

    def decode(self, x):
        self.seen.append((self.where, self.tiled))
        self.fails(self)
        return x


class Board:
    def __init__(self):
        self.images = []

    def add_image(self, tag, image, step, dataformats):
        assert dataformats == 'HWC' and image.dtype == np.uint8
        self.images.append((tag, image.shape, step))


def one_rank(tmp_path, samples=2, ema=None, **table):
    config = {KEY: {'every_n_steps': 2, 'prompts': [f'prompt {i}' for i in range(samples)], 'steps': 3, 'cfg': 1, **table}}
    if ema is not None:
        config['ema_decay'] = 0.9
    apply_preview_config_defaults(config)
    model, network = tiny_model(), Network()
    model.get_preprocess_media_file_fn = Preprocess
    previews = Previews(config, model, {'resolutions': [32]})
    for sample in previews.samples:
        sample.batches = {'cond': {'latents': torch.zeros(1, 3, 4, 4), 'mask': None}}
    previews.vae = Vae()
    grid = types.SimpleNamespace(get_data_parallel_rank=lambda: 0, get_data_parallel_world_size=lambda: 1,
                                 get_data_parallel_group=lambda: None)
    engine = types.SimpleNamespace(grid=grid, num_stages=1, module=network, device=torch.device('cpu:0'))
    board = Board()
    previews.start(engine, network, ema, tmp_path, tb_writer=board)
    return types.SimpleNamespace(previews=previews, model=model, network=network, vae=previews.vae, board=board, folder=tmp_path / 'previews')


def test_a_round_saves_logs_and_leaves_the_training_alone(tmp_path):
    run = one_rank(tmp_path)
    run.network.train()
    before = torch.get_rng_state()
    assert run.previews.make(2, x_axis=64) is True
    assert torch.equal(torch.get_rng_state(), before)
    assert run.network.training and set(run.network.modes) == {(False, False)} and len(run.network.modes) == 6
    assert run.model.calls == ['inference', 'training']
    assert run.board.images == [('preview/00', (4, 4, 3), 64), ('preview/01', (4, 4, 3), 64)]
    image = np.asarray(Image.open(run.folder / 'step2/00.png'))
    assert (image == 64).all()
    # Off the GPU again.
    assert run.vae.where == 'cpu'
    text = (run.folder / 'prompts.txt').read_text()
    assert '00: prompt 0\n' in text and 'steps 3' in text and 'guidance' not in text


def test_when_previews_are_due(tmp_path):
    previews = one_rank(tmp_path, every_n_epochs=3).previews
    assert [previews.due(step) for step in (1, 2, 3, 4)] == [False, True, False, True]
    assert [previews.due(1, epoch) for epoch in (None, 1, 2, 3)] == [False, False, False, True]
    # One step may end several epochs.
    assert [previews.due(1, range(*ends)) for ends in ((1, 3), (2, 5), (4, 4), (4, 7))] == [False, True, False, True]


def test_the_vae_stays_where_the_data_loader_uses_it(tmp_path):
    run = one_rank(tmp_path)
    run.previews.vae_in_loader = True
    run.previews.make(2)
    assert run.vae.where == 'cpu:0' and run.vae.seen
    # Also after a decode that had to go to the CPU.
    run.vae.fails = lambda vae: out_of_memory(vae) if vae.where == 'cpu:0' else None
    run.previews.make(4)
    assert run.vae.seen[-1] == ('cpu', False) and run.vae.where == 'cpu:0'


def test_one_sample_that_fails_does_not_stop_the_others_or_the_training(tmp_path, capsys):
    run = one_rank(tmp_path)

    def fails(call):
        if call == 2:
            raise ValueError('no such layer')
    run.network.fails = fails
    assert run.previews.make(2) is True
    assert 'the preview of sample 0 (model) at step 2 failed: ValueError: no such layer (test_preview.py:' in capsys.readouterr().out
    assert sorted(p.name for p in (run.folder / 'step2').iterdir()) == ['01.png'] and run.network.training


def test_a_forward_that_fails_on_one_of_several_gpus_ends_the_run(tmp_path):
    """The others are in the same forward and would wait for it."""
    run = one_rank(tmp_path)
    run.previews.together = True

    def fails(call):
        raise ValueError('no such layer')
    run.network.fails = fails
    with pytest.raises(ValueError, match='no such layer'):
        run.previews.make(2)


def _zero3_rank(rank, folder, where, bad):
    import deepspeed
    import torch.distributed as dist
    deepspeed.init_distributed('gloo', auto_mpi_discovery=False, init_method=f'file://{folder}/init', rank=rank, world_size=2,
                               verbose=False)
    preview._object_device = lambda: None
    run = one_rank(Path(folder), samples=3)
    run.previews.together, run.previews.replica = True, rank
    run.network.fails = lambda call: dist.barrier()     # the gathers of ZeRO-3
    sampler = run.model.preview_sample

    def preview_sample(sample, forward):
        calls = 0

        def counted(*args):
            nonlocal calls
            calls += 1
            if rank in bad and sample is run.previews.samples[1] and calls == where:
                raise MemoryError('no host memory left')
            return forward(*args)
        x = sampler(sample, counted)
        if rank in bad and sample is run.previews.samples[1] and where == 'end':
            raise MemoryError('no host memory left')
        return x
    run.model.preview_sample = preview_sample
    assert run.previews.make(2) is True
    Path(folder, f'forwards{rank}').write_text(str(len(run.network.modes)))


@pytest.mark.parametrize('where, bad, forwards', [(1, [1], 6), (3, [1], 8), ('end', [0], 9), (2, [0, 1], 7)])
def test_with_zero3_a_sample_one_gpu_gives_up_is_given_up_by_all(where, bad, forwards, tmp_path, capfd):
    """They used to be in different samples from there on, and to wait for each other for ever."""
    context = mp.spawn(_zero3_rank, args=(str(tmp_path), where, bad), nprocs=2, join=False)
    ended = [process.join(60) or process.exitcode for process in context.processes]
    for process in context.processes:
        process.kill()
    out = capfd.readouterr().out
    assert ended == [0, 0], out
    assert [(tmp_path / f'forwards{rank}').read_text() for rank in range(2)] == [str(forwards)] * 2
    assert sorted(p.name for p in (tmp_path / 'previews/step2').iterdir()) == ['00.png', '02.png']
    assert out.count('the preview of sample 1 (model) at step 2 failed: MemoryError: no host memory left') == 1


def test_a_model_that_gives_nan_is_named(tmp_path, capsys):
    run = one_rank(tmp_path, samples=1)
    with torch.no_grad():
        run.network.want.fill_(float('nan'))
    assert run.previews.make(2)
    assert 'FloatingPointError: the model gave NaN or inf at step 1' in capsys.readouterr().out


def test_sigterm_stops_a_round(tmp_path, monkeypatch, capsys):
    run = one_rank(tmp_path)
    monkeypatch.setattr(stop_signal, '_received', False)

    def fails(call):
        if call == 4:
            stop_signal._received = True
    run.network.fails = fails
    assert run.previews.make(2) is False
    assert len(run.network.modes) == 4 and not (run.folder / 'step2').exists()
    assert 'Previews of step 2: stopped for SIGTERM' in capsys.readouterr().out
    assert run.network.training and run.model.calls == ['inference', 'training']


def out_of_memory(vae):
    raise torch.OutOfMemoryError('CUDA out of memory')


def test_an_image_too_large_for_the_gpu_is_decoded_in_tiles_and_then_on_the_cpu(tmp_path):
    run = one_rank(tmp_path, samples=1)
    run.vae.fails = lambda vae: out_of_memory(vae) if not vae.tiled else None
    run.previews.make(2)
    assert run.vae.seen == [('cpu:0', False), ('cpu:0', True)] and not run.vae.tiled and (run.folder / 'step2/00.png').exists()

    run.vae.seen.clear()
    run.vae.fails = lambda vae: out_of_memory(vae) if len(vae.seen) < 3 else None
    run.previews.make(4)
    assert run.vae.seen == [('cpu:0', False), ('cpu:0', True), ('cpu', False)] and (run.folder / 'step4/00.png').exists()


def test_a_tiled_decode_that_fails_is_followed_by_the_cpu(tmp_path):
    run = one_rank(tmp_path, samples=1)

    def fails(vae):
        if vae.tiled:
            raise IndexError('too many indices for tensor of dimension 4')
        if len(vae.seen) == 1:
            out_of_memory(vae)
    run.vae.fails = fails
    run.previews.make(2)
    assert [tiled for _, tiled in run.vae.seen] == [False, True, False] and (run.folder / 'step2/00.png').exists()


def test_an_expert_of_a_part_of_the_noise_levels_is_named(tmp_path, capsys):
    run = one_rank(tmp_path)
    assert 'noise levels' not in capsys.readouterr().out
    run.model.model_config = {'min_t': 0.875}
    run.previews.start(run.previews.engine, run.network, None, tmp_path)
    assert 'trains the noise levels 0.875 to 1 only' in capsys.readouterr().out


def test_what_the_loaded_checkpoint_has_no_use_for_goes_at_the_start(tmp_path):
    run = one_rank(tmp_path)
    run.model.preview_unused = ('guidance', 'negative_prompt')
    run.previews.start(run.previews.engine, run.network, None, tmp_path)
    assert all('negative_prompt' not in sample.settings for sample in run.previews.samples)


def test_replicas_share_the_samples_out(tmp_path):
    previews = one_rank(tmp_path, samples=5).previews
    previews.replicas, mine = 2, []
    for previews.replica in range(2):
        mine.append(previews._mine())
    assert mine == [[0, 2, 4], [1, 3]]
    # [zero] stage = 3: a forward takes all of them.
    previews.together = True
    assert previews._mine() == [0, 1, 2, 3, 4]


def test_with_zero3_only_the_first_replica_decodes_and_saves(tmp_path):
    run = one_rank(tmp_path)
    run.previews.together, run.previews.replica = True, 1
    run.previews.make(2)
    # It took its part in every forward.
    assert len(run.network.modes) == 6 and run.vae.seen == [] and not (run.folder / 'step2').exists()


def test_an_fp8_run_samples_without_its_fp8_casts(tmp_path, monkeypatch):
    run, inside = one_rank(tmp_path, samples=1), []

    @contextlib.contextmanager
    def disabled():
        inside.append('off')
        yield
        inside.append('on')
    monkeypatch.setattr(preview.fp8_training, 'disabled', disabled)
    run.network.fails = lambda call: inside.append(call)
    run.previews.make(2)
    assert inside == ['off', 1, 2, 3, 'on']


def test_an_image_that_fits_nowhere_is_a_warning(tmp_path, capsys):
    run = one_rank(tmp_path, samples=1)
    run.vae.fails = out_of_memory
    assert run.previews.make(2)
    assert 'failed: OutOfMemoryError: CUDA out of memory' in capsys.readouterr().out and not run.vae.tiled


def test_a_vae_that_overflows_is_replaced_by_an_fp32_one(tmp_path, capsys):
    run = one_rank(tmp_path)
    good, asked = Vae(), []

    def load_vae(dtype):
        asked.append(dtype)
        return good
    run.model.load_vae = load_vae
    run.vae.decode = lambda x: x * float('nan')
    run.previews.vae_in_loader = True
    run.previews.make(2)
    assert asked == [torch.float32] and len(good.seen) == 2 and (run.folder / 'step2/01.png').exists()
    # The loader keeps its own on the GPU; the new one is only for the previews.
    assert run.vae.where == 'cpu:0' and good.where == 'cpu'
    good.decode = lambda x: x / 0 * 0
    run.previews.make(4)
    assert len(asked) == 1 and 'the VAE gave NaN or inf' in capsys.readouterr().out


class Average:
    is_adapter = False
    following = False

    def __init__(self, shadow):
        self.shadow, self.waited = shadow, 0

    def wait(self):
        self.waited += 1


def test_the_average_takes_the_place_of_the_weights_and_gives_it_back(tmp_path):
    ema = Average({})
    run = one_rank(tmp_path, samples=1, ema=ema, weights='both')
    run.network.want.original_name = 'want'
    from utils.ema import saved_key
    ema.shadow = {saved_key(run.network.want, False): torch.tensor(0.75)}
    before = run.network.want.detach().clone()
    run.previews.make(2)
    assert torch.equal(run.network.want, before) and ema.waited == 1
    images = {p.stem: int(np.asarray(Image.open(p)).max()) for p in (run.folder / 'step2').iterdir()}
    assert images == {'00_model': 64, '00_ema': 191}
    assert [tag for tag, *_ in run.board.images] == ['preview/00_ema', 'preview/00_model']

    # Until ema_start_step it is the weights: one round of them.
    ema.following = True
    run.previews.make(4)
    assert [p.name for p in (run.folder / 'step4').iterdir()] == ['00.png']


def test_sigterm_during_the_average_gives_the_weights_back(tmp_path, monkeypatch):
    ema = Average({})
    run = one_rank(tmp_path, samples=1, ema=ema)
    run.network.want.original_name = 'want'
    ema.shadow = {'want': torch.tensor(0.75)}
    monkeypatch.setattr(stop_signal, '_received', False)
    run.network.fails = lambda call: setattr(stop_signal, '_received', True)
    assert run.previews.make(2) is False
    assert float(run.network.want.detach()) == 0.25


def test_a_model_that_cannot_be_sampled_trains_without_previews(tmp_path, capsys):
    run = one_rank(tmp_path)
    real = run.model.prepare_inputs
    run.model.prepare_inputs = lambda batch, timestep_quantile=None: (real(batch, timestep_quantile)[0], (torch.zeros(1), torch.empty(0)))
    engine, network = run.previews.engine, run.network
    run.previews.start(engine, network, None, tmp_path)
    assert '[preview] is ignored: tiny:' in capsys.readouterr().out
    assert run.previews.make(2) is True and not run.previews.due(2) and network.modes == []


def test_the_guidance_of_a_distilled_model_is_the_samples(tmp_path):
    run = one_rank(tmp_path, samples=1)
    run.previews.samples[0].settings['guidance'] = 3.5
    run.model.model_config['guidance'] = 1.0
    seen = []
    real = run.model.prepare_inputs
    run.model.prepare_inputs = lambda *args, **kwargs: seen.append(run.model.model_config['guidance']) or real(*args, **kwargs)
    run.previews.make(2)
    assert set(seen) == {3.5} and run.model.model_config == {'guidance': 1.0}


def test_a_video_is_a_file_and_a_strip_of_its_frames(tmp_path):
    pytest.importorskip('imageio')
    frames = np.random.default_rng(0).integers(0, 255, (9, 64, 96, 3), dtype=np.uint8)
    path, strip = preview.write_frames(tmp_path / 'previews' / '00', frames, 16)
    assert Path(path).suffix == '.mp4' and Path(path).stat().st_size > 0 and strip.ndim == 3 and strip.dtype == np.uint8


def test_the_caching_calls_the_previews_before_it_frees_the_encoders_and_keeps_the_vae(monkeypatch):
    import utils.dataset as dataset_util
    vae, text_encoder = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)

    def manager():
        m = object.__new__(dataset_util.DatasetManager)
        m.datasets, m.multi_node, m.text_encoders, m.model = [], False, [text_encoder], types.SimpleNamespace(name='tiny')
        m.vae, m.submodels, m.vae_in_loader, m.keep_models_loaded = vae, [vae, text_encoder], False, False
        m._cache_on_rank_0s_node = lambda what: seen.append(what)
        return m
    seen = []
    monkeypatch.setattr(dataset_util.dist, 'barrier', lambda: None)
    monkeypatch.setattr(dataset_util, 'is_main_process', lambda: True)
    monkeypatch.setattr(dataset_util, 'agree_on_tag_repeats', lambda digests: None)
    monkeypatch.setattr(dataset_util, 'agree_on_kept', lambda masks: [])
    manager().cache(before_unload=lambda: seen.append(text_encoder.weight.device.type), keep_vae=True)
    assert seen == ['all', 'cpu'] and vae.weight.device.type == 'cpu' and text_encoder.weight.device.type == 'meta'
    manager().cache()
    assert vae.weight.device.type == 'meta'
