"""Images (or videos) made from your own prompts while the model trains.

    [preview]
    every_n_steps = 500               # and/or every_n_epochs; before_first_step = true for the untrained model
    prompts = ['a red fox in the snow', 'a street at night, rain']
    width = 1024
    height = 1024
    # frames, seed, steps, cfg, shift, negative_prompt, guidance: the model's own settings when left out
    # weights = 'ema'                 # 'ema' (the default with ema_decay), 'model' or 'both'

    [[preview.sample]]                # a prompt with settings of its own, and reference images
    prompt = 'the same person, reading in a library'
    reference_images = ['/data/person.png']
    seed = 7

They go to <run_dir>/previews/step<N>/, TensorBoard and wandb.

One sampler serves every model, because it reads all it needs off the model's own prepare_inputs, the function that
builds the training batches. Whatever a model's packing, sign and timestep conventions are, a training input is
x = a x0 + b n and the target the layers are trained to predict is c x0 + d n, for the clean latents x0 and the noise n:
flow models, SDXL's eps and v predictions and Cosmos's x0 prediction are choices of a, b, c, d. Preparing a batch of ones
without noise and one of zeros with noise 1 gives the four numbers at a noise level. A step then solves the two equations
for x0 and n and mixes them again at the next, lower noise level (an Euler step for a flow model, DDIM for SDXL). So the
layers see the inputs they are trained on, and a model needs only its settings and its VAE's decoder here
(CommonPipeline.preview_*).

The prompts and the reference images are encoded once, at start-up, before the text encoders are freed. The samples are
shared out over the data-parallel replicas; with pipeline stages the stages of a replica run each forward together, and
with [zero] stage = 3 all GPUs run every sample together, as they hold the weights together.
"""

import contextlib
import dataclasses
import io
import math
import os
import time
import traceback
from inspect import signature
from pathlib import Path

import numpy as np
import torch
import torch.distributed as torch_dist
from torch import nn

from utils import fp8_training, stop_signal
from utils.batch_device import HostNoise, input_device, to_device
from utils.common import all_ok, empty_cuda_cache, is_main_process, wait_until_visible, warn_ignored, write_atomic
from utils.isolate_rng import isolate_rng
from utils.step_timing import suspended

KEY = 'preview'
WHEN_KEYS = ('every_n_steps', 'every_n_epochs', 'before_first_step')
# What the table sets for every sample and a [[preview.sample]] for itself.
SETTING_KEYS = ('width', 'height', 'frames', 'seed', 'steps', 'cfg', 'shift', 'negative_prompt', 'guidance')
WEIGHTS = ('ema', 'model', 'both')
# Timestep settings of [model] that shape what a run trains on. During a preview prepare_inputs gets the noise level the
# sampler asks for, so they are set aside.
TRAINING_NOISE_KEYS = ('shift', 'image_shift', 'flux_shift', 'lumina_shift', 'sigmoid_scale', 'min_t', 'max_t',
                       'first_frame_conditioning_p')
DEFAULT_SIDE = 1024
STRIP_HEIGHT = 256


class Unsupported(Exception):
    """This model, or this run's setup, cannot make previews: said once, and training goes on without them."""


class Interrupted(Exception):
    """SIGTERM arrived."""


class FailedElsewhere(Exception):
    """[zero] stage = 3: another GPU could not go on with the sample all of them make."""


@dataclasses.dataclass
class Sample:
    prompt: str
    reference_images: tuple = ()
    settings: dict = dataclasses.field(default_factory=dict)
    # {'cond': batch, 'uncond': batch}, as prepare_inputs takes them
    batches: dict = dataclasses.field(default_factory=dict)
    # The settings the config names; the others are the model's defaults.
    named: tuple = ()

    def __getitem__(self, key):
        return self.settings[key]


def _check_settings(table, where):
    settings = {}
    for key in SETTING_KEYS:
        if key not in table:
            continue
        value = table[key]
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if key == 'negative_prompt':
            valid, wanted = isinstance(value, str), 'a string'
        elif key in ('width', 'height', 'frames', 'steps'):
            valid, wanted = type(value) is int and value >= 1, 'a whole number of at least 1'
        elif key == 'seed':
            valid, wanted = type(value) is int and value >= 0, 'a whole number of at least 0'
        elif key == 'shift':
            valid, wanted = number and value > 0 and math.isfinite(value), 'a number above 0'
        else:
            valid, wanted = number and value >= 0 and math.isfinite(value), 'a number of at least 0'
        if not valid:
            raise ValueError(f'{key} in {where} must be {wanted}, got {value!r}')
        settings[key] = value
    return settings


def _sample_of(entry):
    if not isinstance(entry, dict) or not isinstance(entry.get('prompt'), str):
        raise ValueError(f'a [[preview.sample]] needs a prompt (a string), got {entry!r}')
    references = entry.get('reference_images', [])
    if isinstance(references, str):
        references = [references]
    if not isinstance(references, list) or not all(isinstance(path, str) for path in references):
        raise ValueError(f'reference_images in [[preview.sample]] must be a list of image paths, got {references!r}')
    if unknown := sorted(set(entry) - {'prompt', 'reference_images', *SETTING_KEYS}):
        warn_ignored(f'[[preview.sample]] has unknown keys, which are ignored: {", ".join(unknown)}')
    if missing := [path for path in references if not os.path.isfile(path)]:
        raise ValueError(f'reference_images in [[preview.sample]]: no such file: {", ".join(missing)}')
    return Sample(entry['prompt'], tuple(references), _check_settings(entry, '[[preview.sample]]'))


def apply_preview_config_defaults(config):
    """Validate [preview] and turn its prompts into Samples (config['preview']['samples']). A table that asks for nothing is
    taken out with a warning."""
    if KEY not in config:
        return
    table = config[KEY]
    if not isinstance(table, dict):
        raise ValueError(f'{KEY} must be a table: write [preview], got {table!r}')
    entries = table.get('sample', [])
    if not isinstance(entries, list):
        raise ValueError('write each sample of [preview] with double brackets: [[preview.sample]]')
    known = {*WHEN_KEYS, *SETTING_KEYS, 'prompts', 'sample', 'weights'}
    if unknown := sorted(set(table) - known):
        warn_ignored(f'[preview] has unknown keys, which are ignored: {", ".join(unknown)}')
    when = {}
    for key in ('every_n_steps', 'every_n_epochs'):
        value = table.get(key, 0)
        if type(value) is not int or value < 0:
            raise ValueError(f'{key} in [preview] must be a whole number (0: never), got {value!r}')
        when[key] = value
    when['before_first_step'] = table.get('before_first_step', False)
    if not isinstance(when['before_first_step'], bool):
        raise ValueError(f'before_first_step in [preview] must be true or false, got {when["before_first_step"]!r}')
    prompts = table.get('prompts', [])
    if isinstance(prompts, str):
        prompts = [prompts]
    if not isinstance(prompts, list) or not all(isinstance(prompt, str) for prompt in prompts):
        raise ValueError(f'prompts in [preview] must be a list of strings, got {prompts!r}')
    shared = _check_settings(table, '[preview]')
    samples = [Sample(prompt) for prompt in prompts] + [_sample_of(entry) for entry in entries]
    for sample in samples:
        sample.settings = {**shared, **sample.settings}
    weights = table.get('weights', 'ema' if 'ema_decay' in config else 'model')
    if weights not in WEIGHTS:
        raise ValueError(f'weights in [preview] must be one of {", ".join(WEIGHTS)}, got {weights!r}')
    if weights != 'model' and 'ema_decay' not in config:
        warn_ignored(f"[preview] weights = '{weights}' is ignored: ema_decay is not set, so there is only the model itself.")
        weights = 'model'
    if not samples or not any(when.values()):
        warn_ignored('[preview] is ignored: ' + ('it has no prompts and no [[preview.sample]].' if not samples else
                                                'none of every_n_steps, every_n_epochs and before_first_step is set.'))
        del config[KEY]
        return
    config[KEY] = {**when, 'weights': weights, 'samples': samples}


@contextlib.contextmanager
def _noise(alpha, beta, rows):
    """prepare_inputs draws its noise as alpha * latents + beta inside. Anything else it draws is the same each time, and the
    same for every row: an image is made and trained in batches of other sizes and at other places in them."""
    real, real_randn = torch.randn_like, torch.randn

    def randn_like(like, **kwargs):
        return alpha * like + beta

    def randn(*size, **kwargs):
        size = tuple(size[0]) if size and not isinstance(size[0], int) else size
        if len(size) > 1 and size[0] == rows > 1:
            return real_randn((1, *size[1:]), **kwargs).repeat(rows, *[1] * (len(size) - 1))
        return real_randn(size, **kwargs)

    torch.random.default_generator.manual_seed(0)
    torch.randn_like, torch.randn = randn_like, randn
    try:
        yield
    finally:
        torch.randn_like, torch.randn = real, real_randn


@contextlib.contextmanager
def _replaced(table, values, removed=()):
    """The dict with other values inside, and without `removed`."""
    before = dict(table)
    table.update(values)
    for key in removed:
        table.pop(key, None)
    try:
        yield
    finally:
        table.clear()
        table.update(before)


@contextlib.contextmanager
def sampling_noise_levels(model):
    """prepare_inputs(batch, timestep_quantile=q) gives the noise level q itself, not the q-quantile of what a run trains
    on. What a model adds to its [model] keys is in its preview_noise_levels."""
    table = getattr(model, 'model_config', None)
    with contextlib.ExitStack() as stack:
        if isinstance(table, dict):
            stack.enter_context(_replaced(table, {'timestep_sample_method': 'uniform'}, TRAINING_NOISE_KEYS))
        stack.enter_context(model.preview_noise_levels())
        yield


class Denoiser:
    """One sample's x = a x0 + b n, target = c x0 + d n, read off model.prepare_inputs. States and predictions are
    float32 on the CPU, in the layout of the batch's latents. The layers' inputs are made on the GPU the layers are on
    (model.layer_inputs_device, once there is an engine), from a copy of the batch that is gone after each forward."""

    def __init__(self, model, batches):
        self.model = model
        self.batches = batches
        # Zeros of the shape and range the model noises: pixels for a model without a VAE.
        self.like = torch.zeros(batches['cond']['latents'].shape)
        self._levels = {}
        self._target = None

    def _prepare(self, state, alpha, beta, quantile, branch='cond', device=None):
        batch = dict(self.batches[branch])
        batch['latents'] = state
        if device is not None:
            batch = to_device(batch, device)
        batch['latents'] = self.model.preview_latents(batch['latents'])
        with _noise(alpha, beta, len(state)), contextlib.nullcontext() if device is None else HostNoise():
            return self.model.prepare_inputs(batch, timestep_quantile=quantile)

    def level(self, quantile):
        """(a, b, c, d) of the noise level."""
        quantile = min(max(float(quantile), 0.0), 1 - 1e-6)
        if quantile not in self._levels:
            numbers = []
            for state, beta in ((self.like + 1, 0.0), (self.like, 1.0)):
                features, label = self._prepare(state, 0.0, beta, quantile)
                numbers.append([float(t.flatten()[0]) for t in (self.model.preview_noisy_input(features), label[0])])
            (a, c), (b, d) = numbers
            if not all(map(math.isfinite, (a, b, c, d))) or abs(a * d - b * c) < 1e-9 or abs(a + b) < 1e-9:
                raise Unsupported(f'{self.model.name}: its training inputs do not tell the image from the noise '
                                  f'(a={a:.3g}, b={b:.3g}, c={c:.3g}, d={d:.3g})')
            self._levels[quantile] = a, b, c, d
        return self._levels[quantile]

    def features(self, x, quantile, branch):
        """The layers' inputs for the state x, which is already at the noise level."""
        from utils.dataset import split_batch
        a, b, _, _ = self.level(quantile)
        # Latents x / (a + b) with that same tensor as the noise: a and b times it add up to x, however it is packed.
        features, label = self._prepare(x / (a + b), 1.0, 0.0, min(max(float(quantile), 0.0), 1 - 1e-6), branch,
                                        getattr(self.model, 'layer_inputs_device', None))
        return split_batch((features, label), 1)[0][0]

    def _open_target(self):
        """The target's packing as a linear map, whose transpose autograd gives: the way back for a prediction."""
        _, _, c, d = self.level(0.5)
        sign = max((0.0, 1.0, -1.0), key=lambda s: abs(c + s * d))
        self._sign, self._scale = sign, c + sign * d
        with torch.enable_grad():
            generator = torch.Generator().manual_seed(1)
            self._state = torch.randn(self.like.shape, generator=generator).requires_grad_()
            self._target = self._prepare(self._state, sign, 0.0, 0.5)[1][0]
        if not self._target.requires_grad:
            raise Unsupported(f'{self.model.name}: its training target does not follow from the latents')
        back = self.unpack(self._target.detach())
        if not torch.allclose(back, self._scale * self._state.detach(), atol=1e-3, rtol=1e-3):
            raise Unsupported(f'{self.model.name}: its training target is not a rearrangement of the latents')

    def unpack(self, prediction):
        """What the layers return, in the layout of the latents."""
        from utils.model_teacher import fit_trailing_dim
        if self._target is None:
            self._open_target()
        prediction = fit_trailing_dim(prediction, self._target).to(self._target.device, self._target.dtype)
        if prediction.shape != self._target.shape:
            raise Unsupported(f'{self.model.name}: the layers return {tuple(prediction.shape)} and the training target is '
                              f'{tuple(self._target.shape)}')
        (back,) = torch.autograd.grad(self._target, self._state, prediction, retain_graph=True)
        return back / self._scale

    def pack(self, values):
        """`values`, in the layout of the latents, in that of the training target."""
        if self._target is None:
            self._open_target()
        return self._prepare(values / self._scale, self._sign, 0.0, 0.5)[1][0].float()

    def spatial(self, states):
        """The states with their height and width as the last two dimensions, as a differentiable rearrangement."""
        return states

    def clean(self):
        """The batch's own images as clean states."""
        if self._target is None:
            self._open_target()
        with _noise(self._sign, 0.0, len(self.like)):
            target = self.model.prepare_inputs(dict(self.batches['cond']), timestep_quantile=0.5)[1][0]
        return self.unpack(target.float()) / self._scale


def split_state(x, prediction, level):
    """(x0, n) of x = a x0 + b n and prediction = c x0 + d n."""
    a, b, c, d = level
    determinant = a * d - b * c
    return (d * x - b * prediction) / determinant, (a * prediction - c * x) / determinant


def noise_share(denoiser, quantile):
    """How much of the state at a noise level is noise, 0..1: the sigma of a flow model."""
    a, b, _, _ = denoiser.level(quantile)
    # The model's unit of noise, where it is not that of the images.
    b = b / getattr(denoiser, 'noise_scale', 1.0)
    return b / (a + b)


def quantile_at_share(denoiser, share):
    """The timestep_quantile at which noise makes up `share` of the state."""
    if abs(noise_share(denoiser, share) - share) < 1e-5:
        return share
    low, high = 0.0, 1.0
    for _ in range(24):
        middle = (low + high) / 2
        low, high = (middle, high) if noise_share(denoiser, middle) < share else (low, middle)
    return high


def step_quantiles(model, sample, denoiser):
    """The timestep_quantile of every step of a sample."""
    if not sample.settings.get('turbo'):
        return [model.preview_quantile(sigma) for sigma in model.preview_sigmas(sample)]
    if sample.settings.get('sigmas'):
        return [quantile_at_share(denoiser, share) for share in sample['sigmas']]
    from utils.turbo.schedule import shift_of
    shift_of(model, sample)
    return [model.preview_quantile(sigma) for sigma in model.turbo_sigmas(sample)]


def denoise(model, sample, run):
    """The clean latents of `sample`. run(features, branch, step) gives the layers' prediction for the features."""
    denoiser = model.rl_denoiser(sample.batches)
    levels = step_quantiles(model, sample, denoiser)
    numbers = [denoiser.level(q) for q in levels]
    ratios = [b / (a + b) for a, b, _, _ in numbers]
    if any(later >= earlier for earlier, later in zip(ratios, ratios[1:])):
        raise Unsupported(f'{model.name}: its noise levels do not fall from step to step')
    generator = torch.Generator().manual_seed(sample['seed'])
    x = numbers[0][1] * torch.randn(denoiser.like.shape, generator=generator)
    for step, (quantile, level) in enumerate(zip(levels, numbers)):
        def predict(branch, conditioning='cond'):
            return denoiser.unpack(run(denoiser.features(x, quantile, conditioning), branch, step))

        # A few-step model has its guidance built in, whatever the model it was made from adds without cfg.
        prediction = predict('cond') if sample.settings.get('turbo') else \
            model.preview_guidance(predict, step, len(levels), sample)
        x0, noise = split_state(x, prediction, level)
        if step + 1 == len(levels):
            return x0
        if sample.settings.get('sampler') == 'lcm':
            noise = torch.randn(denoiser.like.shape, generator=generator)
        x = numbers[step + 1][0] * x0 + numbers[step + 1][1] * noise


def flow_sigmas(steps, shift):
    """steps noise levels from 1 down, evenly spaced and then shifted toward the noise; 0 comes after the last."""
    sigmas = [1 - i / steps for i in range(steps)]
    return [shift * s / (1 + (shift - 1) * s) for s in sigmas]


def default_size(dataset_config):
    """(width, height) the dataset trains at, for samples that name none."""
    for table in (*dataset_config.get('directory', []), dataset_config):
        for size in table.get('size_buckets', []):
            return int(size[0]), int(size[1])
        for resolution in table.get('resolutions', []):
            if isinstance(resolution, (list, tuple)):
                return int(resolution[0]), int(resolution[1])
            return int(resolution), int(resolution)
    return DEFAULT_SIDE, DEFAULT_SIDE


def is_out_of_memory(error):
    return isinstance(error, torch.OutOfMemoryError) or (isinstance(error, RuntimeError) and 'out of memory' in str(error))


def _object_device():
    # Only NCCL moves objects through the GPU.
    return torch.device('cuda', torch.cuda.current_device()) if torch_dist.get_backend() == 'nccl' else None


def _distributed():
    return torch_dist.is_available() and torch_dist.is_initialized() and torch_dist.get_world_size() > 1


def _from_rank_0(value):
    if not _distributed():
        return value
    box = [value]
    torch_dist.broadcast_object_list(box, src=0, device=_object_device())
    return box[0]


def _from_every_rank(value):
    if not _distributed():
        return [value]
    values = [None] * torch_dist.get_world_size()
    torch_dist.all_gather_object(values, value)
    return values


def _unload_comfy(model):
    """A ComfyUI model (or a ModelWrapper of one or several) off the GPU, without the others ComfyUI holds there."""
    import comfy.model_management as mm
    from models.base import ModelWrapper
    if isinstance(model, ModelWrapper):
        # None on a rank that never used it.
        model = vars(model)['_model']
    patchers = [m.patcher for m in (model if isinstance(model, (list, tuple)) else [model]) if hasattr(m, 'patcher')]
    for i in reversed(range(len(mm.current_loaded_models))):
        if any(mm.current_loaded_models[i].model is patcher for patcher in patchers):
            mm.current_loaded_models.pop(i).model_unload()


def _drop_unused(model, sample):
    # A few-step model has steps, whatever the schedule of the model it comes from.
    keys = [key for key in model.preview_unused if key != 'steps' or not sample.settings.get('turbo')]
    if unused := [key for key in keys if key in sample.named]:
        warn_ignored(f'[preview] {", ".join(unused)} ignored: {model.name} has no use for it.')
    for key in keys:
        sample.settings.pop(key, None)


def complete_samples(model, samples, size, preprocess, turbo=None):
    """Fill in what the samples leave open with the model's settings and round their sizes to what it can make. Raises
    ValueError for a sample it cannot make, so that a mistake stops the run before the caching and not after it. turbo: the
    [turbo] table of a run that makes a few-step model, which is sampled as it will be used."""
    takes = getattr(model, 'max_control_images', 0)
    for sample in samples:
        edits = bool(sample.reference_images)
        if sample.settings.get('frames', 1) > 1 and not preprocess.support_video:
            warn_ignored(f'[preview] frames ignored: {model.name} makes images.')
        sample.named = tuple(sample.settings)
        if turbo is not None:
            from utils.turbo.config import preview_settings
            sample.settings = {'width': size[0], 'height': size[1], **preview_settings(model, turbo, edits, sample.settings)}
        else:
            sample.settings = {'width': size[0], 'height': size[1], 'seed': 0, **model.preview_settings(edits), **sample.settings}
        _drop_unused(model, sample)
        sample.settings['width'] = max(round(sample['width'] / preprocess.round_width), 1) * preprocess.round_width
        sample.settings['height'] = max(round(sample['height'] / preprocess.round_height), 1) * preprocess.round_height
        sample.settings['frames'] = preprocess.align_frames(sample['frames']) if preprocess.support_video else 1
        model.preview_check(sample)
        if edits and not takes and not model.preview_starts_from_references():
            warn_ignored(f'reference_images in [[preview.sample]] are ignored: {model.name} takes no reference images here.')
            sample.reference_images = ()
        if takes and len(sample.reference_images) > takes:
            raise ValueError(f'[[preview.sample]] has {len(sample.reference_images)} reference_images; {model.name} takes '
                             f'{takes} at most here')


def encode_samples(model, samples, preprocess):
    """Each sample's batches, as the data loader would hand them to prepare_inputs. On one rank, before the encoders are
    freed."""
    from utils.dataset import sized_controls
    from utils.text_encoding import _batched, _row_to_cpu
    from utils.vae_on_the_fly import VaeOnTheFly
    takes = getattr(model, 'max_control_images', 0)
    for sample in samples:
        sample.batches = {'cond': {'caption': [sample.prompt], 'mask': None}}
        if sample['cfg'] != 1:
            sample.batches['uncond'] = {'caption': [sample.settings.get('negative_prompt', '')], 'mask': None}

    vae_encoding = VaeOnTheFly(model)
    if isinstance(vae_encoding.vae, nn.Module):
        vae_encoding.vae.to('cuda')
    elif hasattr(vae_encoding.vae, 'load_model_if_needed'):
        vae_encoding.vae.load_model_if_needed()
    with torch.no_grad():
        for sample in samples:
            bucket = (sample['width'], sample['height'], sample['frames'])
            shape = (3, bucket[1], bucket[0]) if not preprocess.support_video else (3, bucket[2], bucket[1], bucket[0])
            pixels, references = model.preview_start_image(torch.full(shape, 0.5), sample, preprocess)
            control = None
            if references:
                control = ([sized_controls(preprocess, references, bucket)] if hasattr(preprocess, 'preprocess_control') else
                           preprocess((None, references[0]), None, bucket)[0][0][None])
            torch.manual_seed(sample['seed'])
            media = vae_encoding._encode(pixels[None], control, None)
            for batch in sample.batches.values():
                batch.update(media)
        if isinstance(vae_encoding.vae, nn.Module):
            vae_encoding.vae.to('cpu')
        else:
            _unload_comfy(vae_encoding.vae)
        empty_cuda_cache()

        encoders = model.preview_text_encoders(any(sample.reference_images for sample in samples))
        for text_encoder in encoders:
            if isinstance(text_encoder, nn.Module):
                text_encoder.to('cuda').eval()
            else:
                text_encoder.load_model_if_needed()
            encode = model.get_call_text_encoder_fn(text_encoder)
            takes_control = len(signature(encode).parameters) == 3
            with torch.autocast('cuda', enabled=False):
                for sample in samples:
                    for batch in sample.batches.values():
                        args = [batch['caption'], [sample['frames'] > 1]]
                        if takes_control:
                            files = list(sample.reference_images) if takes else []
                            args.append([files if len(files) > 1 else files[0]] if files else None)
                        for key, value in encode(*args).items():
                            batch[key] = _batched([_row_to_cpu(value[0])])
                if getattr(model, 'cfg', 1) != 1 and getattr(model, 'uncond_dict', None) is None:
                    # minimax_h3 with [model] cfg reads the empty caption's embeddings from here in every batch.
                    model.uncond_dict = {k: _row_to_cpu(v[0]) for k, v in encode([''], [False]).items()}
            if isinstance(text_encoder, nn.Module):
                text_encoder.to('cpu')
            else:
                _unload_comfy(text_encoder)
            empty_cuda_cache()


class StageForwards:
    """Forwards of the layers outside a training step, for a caller that runs on the first stage of each data-parallel
    replica. The other stages follow its commands. Uses self.model."""

    def _attach(self, engine, pipeline_model):
        from utils.zero_engine import ZeroEngine, is_partitioned
        self.engine, self.pipeline_model = engine, pipeline_model
        self.model.layer_inputs_device = input_device(engine, getattr(self.model, 'config', None) or {})
        grid = engine.grid
        self.replica, self.replicas = grid.get_data_parallel_rank(), grid.get_data_parallel_world_size()
        self.stages = engine.num_stages
        self.first = self.stages == 1 or engine.is_first_stage()
        self.zero_engine = isinstance(engine, ZeroEngine)
        # [zero] stage = 3: a forward gathers each layer's weights from all GPUs, so all of them run it.
        self.together = any(is_partitioned(p) for p in pipeline_model.parameters())

    def _tick(self, busy, failed=False):
        """Before every forward, on every rank, and by ranks that are done until all are: whether to stop for SIGTERM,
        whether any rank still runs, and whether one gave up the sample all of them make."""
        received = stop_signal.received()
        if not _distributed():
            return received, busy, failed
        counts = torch.tensor([int(received), int(busy), int(failed)], device=_object_device() or 'cpu')
        torch_dist.all_reduce(counts)
        return bool(counts[0]), bool(counts[1]), bool(counts[2])

    def _go_on(self):
        stop, _, failed = self._tick(True)
        if stop:
            raise Interrupted()
        if failed:
            self._in_forward = False
            raise FailedElsewhere()

    def _command(self, command):
        """What the first stage does next, on every stage of the replica."""
        if self.stages == 1:
            return command
        box = [command]
        torch_dist.broadcast_object_list(box, src=self.engine.grid.stage_to_global(0),
                                         group=self.engine.grid.get_pipe_parallel_group(), device=_object_device())
        return box[0]

    def _run(self, features, *command):
        """One forward for the first stage's features; its prediction, on the first stage. `command` is what _branch takes."""
        self._command(command)
        self._go_on()
        return self._forward(features, *command)

    def _follow(self):
        """The other stages: run what the first stage runs."""
        while (command := self._command(None)) is not None:
            self._go_on()
            self._forward(None, *command)

    def _branch(self, branch, step):
        return self.model.preview_branch(branch, step)

    def _forward(self, features, *command):
        with self._branch(*command):
            if self.stages == 1:
                run = self.engine if self.zero_engine else self.pipeline_model
                # Always a copy, as the engine makes one for a training step: a layer may write into its input.
                output = run(tuple(f.to(self.engine.device, copy=True) for f in features))
                return self._prediction(output)
            return self._pipeline_forward(features)

    def _guidance(self, sample):
        """The guidance embedding of the guidance-distilled models is a [model] key."""
        config = getattr(self.model, 'model_config', None)
        if 'guidance' not in sample.settings or not isinstance(config, dict):
            return contextlib.nullcontext()
        return _replaced(config, {self.model.preview_guidance_key: sample['guidance']})

    @staticmethod
    def _prediction(output):
        # A layer chain that returns more than the prediction (losses, audio) returns the prediction first.
        output = output if torch.is_tensor(output) else output[0]
        return output.detach().float().cpu()

    def _pipeline_forward(self, features, engine=None):
        """engine.eval_batch without its barrier over all ranks: the replicas run different numbers of forwards. _tick,
        before each, is what keeps their collectives apart."""
        from utils.model_teacher import _release_engine_buffers
        engine, grid = engine or self.engine, self.engine.grid
        empty = torch.zeros(1)
        ends = engine.is_first_stage() or engine.is_last_stage()
        _release_engine_buffers(engine)
        engine.reset_activation_shape()
        engine._compute_loss = False
        iterator = engine.data_iterator
        engine.set_dataiterator(iter([(features or (empty,), (empty,))]) if ends else None)
        try:
            engine._exec_schedule(engine._inference_schedule(1))
        finally:
            engine.set_dataiterator(iterator)
        first, last = grid.stage_to_global(0), grid.stage_to_global(engine.num_stages - 1)
        prediction = None
        if engine.is_last_stage():
            torch_dist.send_object_list([self._prediction(engine.fwd_outputs[-1])], dst=first, device=_object_device())
        elif self.first:
            box = [None]
            torch_dist.recv_object_list(box, src=last, device=_object_device())
            prediction = box[0]
        _release_engine_buffers(engine)
        engine.reset_activation_shape()
        return prediction


class Decoding:
    """Pictures of latents, on the first stage. self.vae is what model.get_vae gave. Uses self.model and self.engine."""

    vae_fp32 = False

    def _keep_vae(self, vae_in_loader):
        """Free what decoding does not need. vae_in_loader: the data loader encodes every batch with this VAE."""
        from utils.model_teacher import empty_weights
        self.vae_in_loader = vae_in_loader
        if not self.first:
            # SDXL saves its VAE with the model.
            if isinstance(self.vae, nn.Module) and not vae_in_loader and self.model.name != 'sdxl':
                empty_weights([self.vae])
            self.vae = None
        elif isinstance(self.vae, nn.Module) and getattr(self.vae, 'clip', None) is not None and not vae_in_loader:
            # Wan's image encoder has done its part.
            empty_weights([self.vae.clip])

    def _pixels(self, x, sample):
        return self.model.preview_decode(x, self.vae)

    def _decode(self, x, sample):
        """uint8 frames [F, H, W, 3] of the latents."""
        device = self.engine.device
        attempts = ['as it is', 'tiled', 'on the CPU']
        module = isinstance(self.vae, nn.Module)
        # Undone after the decode: the data loader may encode with this VAE. HunyuanVideo's tiles already.
        if not (module and hasattr(self.vae, 'disable_tiling')) or getattr(self.vae, 'use_spatial_tiling', False):
            attempts.remove('tiled')
        if not module or sample['frames'] > 1:
            # ComfyUI tiles by itself; a video on the CPU would take longer than the training step it interrupts.
            attempts.remove('on the CPU')
        for number, attempt in enumerate(attempts):
            if module:
                self.vae.to('cpu' if attempt == 'on the CPU' else device)
            elif hasattr(self.vae, 'load_model_if_needed'):
                self.vae.load_model_if_needed()
            try:
                if attempt == 'tiled':
                    self.vae.enable_tiling()
                images = self._pixels(x, sample)
                break
            except Exception as error:  # noqa: BLE001
                # HunyuanImage's tiled decode fails for a reason of its own: after the first, any error means the next.
                if number + 1 == len(attempts) or (number == 0 and not is_out_of_memory(error)):
                    raise
            finally:
                if attempt == 'tiled':
                    self.vae.disable_tiling()
            empty_cuda_cache()
        images = images.float().cpu()
        if not torch.isfinite(images).all():
            if self.vae_fp32:
                raise FloatingPointError('the VAE gave NaN or inf')
            # vae_dtype = 'float16' overflows in some VAEs. Encoding falls back per image; here one fp32 VAE takes over.
            self._put_vae_away()
            self.vae, self.vae_fp32, self.vae_in_loader = self.model.load_vae(torch.float32), True, False
            return self._decode(x, sample)
        images = images.reshape(-1, *images.shape[-3:])
        return (images.clamp(0, 1) * 255).round().to(torch.uint8).numpy()

    def _put_vae_away(self):
        """Off the GPU, unless the data loader encodes every batch with it."""
        if self.vae_in_loader:
            if isinstance(self.vae, nn.Module):
                self.vae.to(self.engine.device)
            return
        if isinstance(self.vae, nn.Module):
            self.vae.to('cpu')
        elif self.vae is not None:
            _unload_comfy(self.vae)
        empty_cuda_cache()


class Previews(StageForwards, Decoding):
    """The previews of a run. Every method is a collective."""

    def __init__(self, config, model, dataset_config):
        from utils.turbo import config as turbo_config
        self.table = config[KEY]
        self.samples = self.table['samples']
        self.model = model
        self.disable_block_swap = config.get('disable_block_swap_for_eval', False)
        self.vae = None
        self.enabled = True
        self.preprocess = model.get_preprocess_media_file_fn()
        complete_samples(model, self.samples, default_size(dataset_config), self.preprocess,
                         config['turbo'] if turbo_config.is_on(config) else None)

    def prepare(self):
        """Encode the samples on rank 0 and hand them to every rank. After the caching run, with the text encoders and the
        VAE still loaded."""
        error, reason, encoded = None, None, None
        if is_main_process():
            try:
                with isolate_rng():
                    self.model.encoding_previews = True
                    encode_samples(self.model, self.samples, self.preprocess)
                encoded = self.samples, getattr(self.model, 'uncond_dict', None)
            except Unsupported as e:
                reason = str(e)
            except Exception as e:  # noqa: BLE001
                error = e
            finally:
                self.model.encoding_previews = False
        all_ok(error)
        encoded, reason = _from_rank_0((encoded, reason))
        if reason is not None:
            self._turn_off(reason)
            return
        self.samples, uncond = encoded
        if uncond is not None and getattr(self.model, 'uncond_dict', None) is None:
            self.model.uncond_dict = uncond
        # Kept for decoding: the VAE is freed with the text encoders otherwise.
        with isolate_rng():
            self.vae = self.model.get_vae()

    def _turn_off(self, reason):
        warn_ignored(f'[preview] is ignored: {reason}')
        self.enabled = False
        self.samples = []
        self.vae = None

    def start(self, engine, pipeline_model, ema, run_dir, tb_writer=None, wandb=None, vae_in_loader=False):
        """Once the engine and the EMA exist."""
        self.ema = ema
        self.run_dir = Path(run_dir)
        self.tb_writer, self.wandb = tb_writer, wandb
        self._attach(engine, pipeline_model)
        if not self.enabled:
            return
        self._keep_vae(vae_in_loader)
        reason, error = None, None
        for sample in self.samples:
            # Once more: what a checkpoint is (a PDD bank with its own steps) is known now that it is loaded.
            _drop_unused(self.model, sample)
        if self.first:
            try:
                with sampling_noise_levels(self.model), torch.no_grad(), isolate_rng():
                    for index in self._mine():
                        self.model.preview_probe(self.samples[index])
            except Unsupported as e:
                reason = str(e)
            except Exception as e:  # noqa: BLE001
                error = e
        all_ok(error)
        reasons = [r for r in _from_every_rank(reason) if r is not None]
        if reasons:
            self._turn_off(reasons[0])
        elif is_main_process():
            self._describe()

    def _describe(self):
        folder = self.run_dir / 'previews'
        folder.mkdir(parents=True, exist_ok=True)
        lines = []
        for index, sample in enumerate(self.samples):
            settings = ', '.join(f'{key} {value}' for key, value in sample.settings.items() if value not in ('', None))
            lines.append(f'{index:02d}: {sample.prompt}\n    {settings}')
            lines += [f'    reference: {path}' for path in sample.reference_images]
        write_atomic(folder / 'prompts.txt', ('\n'.join(lines) + '\n').encode('utf-8', 'surrogateescape'))
        when = [f'{key} = {self.table[key]}' for key in WHEN_KEYS if self.table[key]]
        print(f'Previews: {len(self.samples)} samples in {folder} ({", ".join(when)}, weights = {self.table["weights"]})')
        low, high = self.model.preview_trained_levels()
        if low > 0 or high < 1:
            print(f'Previews: this run trains the noise levels {low} to {high} only ([model] min_t, max_t). A preview goes '
                  'through all of them with this one model, so what it does outside that range is in the pictures too.')

    def due(self, step=None, finished_epoch=None):
        """Whether to make them after this step, or after the epochs (a range, or the only one) that ended with it."""
        if not self.enabled:
            return False
        steps, epochs = self.table['every_n_steps'], self.table['every_n_epochs']
        finished = finished_epoch if isinstance(finished_epoch, range) else [] if finished_epoch is None else [finished_epoch]
        return bool((step is not None and steps and step % steps == 0)
                    or (epochs and any(epoch % epochs == 0 for epoch in finished)))

    def _mine(self):
        """The samples this replica makes."""
        return [i for i in range(len(self.samples)) if self.together or i % self.replicas == self.replica]

    def _latents(self, errors):
        """{index: clean latents} of this replica's samples, on its first stage."""
        made = {}
        self._in_forward = False
        if not self.first:
            self._follow()
        else:
            for index in self._mine():
                try:
                    x = self._one(self.samples[index])
                    if self.together:
                        # No GPU starts the next sample before all are done with this one.
                        self._go_on()
                    made[index] = x
                except Interrupted:
                    raise
                except FailedElsewhere:
                    # The GPU it failed on has the reason.
                    pass
                except Exception as error:  # noqa: BLE001
                    if self._in_forward and (self.together or self.stages > 1):
                        # The other GPUs are in the middle of the same forward: nothing brings them back.
                        raise
                    self._in_forward = False
                    errors[index] = _short(error)
                    empty_cuda_cache()
                    if self.together and self._tick(True, failed=True)[0]:
                        raise Interrupted()
            self._command(None)
        while True:
            stop, busy, _ = self._tick(False)
            if stop:
                raise Interrupted()
            if not busy:
                return made

    def _one(self, sample):
        def run(features, branch, step):
            self._in_forward = True
            prediction = self._run(features, branch, step)
            self._in_forward = False
            if not torch.isfinite(prediction).all():
                raise FloatingPointError(f'the model gave NaN or inf at step {step + 1}')
            return prediction

        with self._guidance(sample):
            return self.model.preview_sample(sample, run)

    @contextlib.contextmanager
    def _weights(self, which):
        """The average in the place of the trained weights inside, and the very same weights as before afterwards."""
        if which == 'model':
            yield
            return
        swap = _EmaWeights(self.ema, self.pipeline_model, self.engine)
        swap.put()
        try:
            yield
        except Interrupted:
            swap.restore()
            raise
        # Any other error ends the run, and the other GPUs may not get here: restore() waits for them.
        swap.restore()

    @suspended()
    def make(self, step, x_axis=None):
        """Sample, decode and save. Returns False when SIGTERM cut it short. Nothing in here changes the training: not the
        weights, not the random state."""
        if not self.enabled:
            return True
        from utils.turbo.mixture import mode as mixture_mode
        started = time.monotonic()
        errors, latents = {}, {}
        kinds = {'ema': ['ema'], 'model': ['model'], 'both': ['model', 'ema']}[self.table['weights']]
        if any(_from_every_rank(self.replica == 0 and getattr(self.ema, 'following', False))):
            # Until ema_start_step the average is the weights.
            kinds = ['model']
        module = self.engine.module
        was_training = module.training
        empty_cuda_cache()
        self.model.prepare_block_swap_inference(disable_block_swap=self.disable_block_swap)
        complete = True
        try:
            with torch.no_grad(), isolate_rng(), fp8_training.disabled(), sampling_noise_levels(self.model), \
                    mixture_mode(self.model, 'mixture'):
                module.eval()
                for kind in kinds:
                    failed = {}
                    with self._weights(kind):
                        for index, x in self._latents(failed).items():
                            latents[index, kind] = x
                    errors.update({(index, kind): reason for index, reason in failed.items()})
        except Interrupted:
            complete = False
        finally:
            module.train(was_training)
            empty_cuda_cache()
            self.model.prepare_block_swap_training()
        if complete:
            self._save(step, x_axis if x_axis is not None else step, latents, errors, len(kinds) > 1, started)
        elif is_main_process():
            print(f'Previews of step {step}: stopped for SIGTERM', flush=True)
        return complete

    def _save(self, step, x_axis, latents, errors, both, started):
        folder = self.run_dir / 'previews' / f'step{step}'
        written = {}
        if self.together and self.replica != 0:
            latents = {}
        if latents:
            with torch.no_grad(), isolate_rng():
                for (index, kind), x in latents.items():
                    try:
                        frames = self._decode(x, self.samples[index])
                        name = f'{index:02d}' + (f'_{kind}' if both else '')
                        written[index, kind] = write_frames(folder / name, frames, getattr(self.model, 'framerate', None) or 16)
                    except Exception as error:  # noqa: BLE001
                        errors[index, kind] = _short(error)
                self._put_vae_away()
        everything = _from_every_rank((written, errors))
        if not is_main_process():
            return
        written = {key: value for part, _ in everything for key, value in part.items()}
        errors = {key: value for _, part in everything for key, value in part.items()}
        for (index, kind), reason in sorted(errors.items()):
            print(f'WARNING: the preview of sample {index} ({kind}) at step {step} failed: {reason}. Training goes on.', flush=True)
        for (index, kind), (path, strip) in sorted(written.items()):
            tag = f'preview/{index:02d}' + (f'_{kind}' if both else '')
            try:
                self._log(tag, path, strip, self.samples[index].prompt, x_axis)
            except Exception as error:  # noqa: BLE001
                print(f'WARNING: {path} is saved but not logged: {_short(error)}', flush=True)
        if written:
            print(f'Previews of step {step}: {len(written)} saved in {folder} ({time.monotonic() - started:.0f} s)', flush=True)

    def _log(self, tag, path, strip, prompt, x_axis):
        if strip is None:
            from PIL import Image
            wait_until_visible(path, 'the preview another node wrote', seconds=30)
            strip = np.asarray(Image.open(path))
            media = strip
        else:
            media = None
        if self.tb_writer is not None:
            self.tb_writer.add_image(tag, strip, x_axis, dataformats='HWC')
        if self.wandb is not None:
            self.wandb.log({tag: self.wandb.Image(media, caption=prompt) if media is not None else
                            self.wandb.Video(str(path), caption=prompt), 'step': x_axis})


def _short(error):
    text = ' '.join(str(error).split())
    where = traceback.extract_tb(error.__traceback__)
    at = f' ({Path(where[-1].filename).name}:{where[-1].lineno})' if where else ''
    return f'{type(error).__name__}: {text[:300]}{at}'


class _EmaWeights:
    """Puts the average into the model's trained parameters, on every replica, and takes it out again bit for bit. Only one
    replica of a stage holds the average (utils/ema.py); the others get it from that one."""

    def __init__(self, ema, pipeline_model, engine):
        from utils.ema import saved_key
        from utils.zero_engine import is_partitioned
        grid = engine.grid
        self.ema = ema
        self.engine = engine
        self.device = engine.device
        self.holds = grid.get_data_parallel_rank() == 0
        self.group = grid.get_data_parallel_group()
        self.replicas = grid.get_data_parallel_world_size()
        self.source = torch_dist.get_process_group_ranks(self.group)[0] if self.replicas > 1 else 0
        self.params = {}
        for p in pipeline_model.parameters():
            key = saved_key(p, ema.is_adapter) if p.requires_grad else None
            if key is not None:
                self.params.setdefault(key, p)
        self.partitioned = any(map(is_partitioned, self.params.values()))
        self.backup = {}

    def _share(self):
        if self.replicas > 1:
            for p in self.params.values():
                # Block swap keeps some weights on the CPU, which NCCL cannot send.
                value = p.data.to(self.device)
                torch_dist.broadcast(value, src=self.source, group=self.group)
                if value is not p.data:
                    p.data.copy_(value)

    @torch.no_grad()
    def put(self):
        from utils.zero_engine import gathered
        self.ema.wait()
        error = None
        try:
            if self.partitioned:
                self.backup = {key: p.ds_tensor.detach().to('cpu', copy=True) for key, p in self.params.items()}
            elif self.holds:
                self.backup = {key: p.detach().to('cpu', copy=True) for key, p in self.params.items()}
        except Exception as e:  # noqa: BLE001
            error = e
        all_ok(error)
        for key, p in self.params.items():
            with gathered([p], modifier_rank=self.source) if self.partitioned else contextlib.nullcontext():
                if self.holds:
                    p.data.copy_(self.ema.shadow[key].to(p.device))
        if not self.partitioned:
            self._share()

    @torch.no_grad()
    def restore(self):
        if self.partitioned:
            # DeepSpeed leaves small parameters gathered after a forward: the average, which the next step would train with.
            self.engine.optimizer.parameter_offload.partition_all_parameters()
        for key, value in self.backup.items():
            p = self.params[key]
            (p.ds_tensor if self.partitioned else p.data).copy_(value)
        if not self.partitioned:
            self._share()
        self.backup = {}


def write_frames(path, frames, framerate):
    """The image as <path>.png or the video as <path>.mp4. Returns the file and, for a video, a strip of its first, middle
    and last frame for TensorBoard."""
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    if len(frames) == 1:
        buffer = io.BytesIO()
        Image.fromarray(frames[0]).save(buffer, format='PNG')
        file = path.with_name(path.name + '.png')
        write_atomic(file, buffer.getvalue())
        return file, None
    import imageio.v3 as iio
    file = path.with_name(path.name + '.mp4')
    partial = path.with_name(f'.{path.name}.partial.mp4')
    iio.imwrite(partial, frames, fps=framerate, codec='libx264', macro_block_size=1)
    os.replace(partial, file)
    height, width = frames.shape[1:3]
    size = max(round(width * STRIP_HEIGHT / height), 1), STRIP_HEIGHT
    strip = [np.asarray(Image.fromarray(frames[i]).resize(size)) for i in (0, len(frames) // 2, -1)]
    return file, np.concatenate(strip, axis=1)
