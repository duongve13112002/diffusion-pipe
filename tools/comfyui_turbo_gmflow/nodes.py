import json

import torch
from tqdm.auto import trange

import comfy.samplers
import comfy.utils
import folder_paths
from safetensors import safe_open

from .gmflow import MixtureHead, grid, mixture_of, resolve, substeps, temperature_for, unfolded


class Schedule:
    """The share of noise at a position 0..1 of the model's schedule, and back."""

    def __init__(self, settings, shift=0.0):
        self.shift = shift or settings.get('shift')
        self.curve = settings.get('curve')

    def share(self, position):
        if self.shift:
            return self.shift * position / (1 + (self.shift - 1) * position)
        return _between(position, *self.curve)

    def position(self, share):
        if self.shift:
            return share / (self.shift - (self.shift - 1) * share)
        positions, shares = self.curve
        return _between(share, shares, positions)


def _between(x, xs, ys):
    i = min(max(sum(value <= x for value in xs), 1), len(xs) - 1)
    share = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
    return ys[i - 1] + min(max(share, 0.0), 1.0) * (ys[i] - ys[i - 1])


def _scales(sampling, sigma, like):
    """(a, b) of ComfyUI's state a x0 + b n at this sigma."""
    one = torch.ones_like(like[:1])
    a = sampling.noise_scaling(sigma, torch.zeros_like(one), one)
    b = sampling.noise_scaling(sigma, one, torch.zeros_like(one))
    return float(a.flatten()[0]), float(b.flatten()[0])


def put_head(model, state, settings):
    """A clone of the ComfyUI model with the output layer of the file in the place of its own. Returns it and the layer."""
    patched = model.clone()
    path, modulation = settings['head_comfy']
    network = patched.get_model_object('diffusion_model')
    before = resolve(network, path)
    if isinstance(before, MixtureHead):
        raise ValueError('this model has the output layer of a few-step model already')
    head = MixtureHead(before, settings['components'], settings['pixels'], None, settings['pixels_first'])
    head.take(state)
    head.mode = 'mixture'
    head.last = None
    patched.add_object_patch(f'diffusion_model.{path}', head)
    if modulation is not None:
        watched = patched.get_model_object(f'diffusion_model.{modulation}').forward

        def watch(x, *args, **kwargs):
            head.watch(x)
            return watched(x, *args, **kwargs)
        patched.add_object_patch(f'diffusion_model.{modulation}.forward', watch)
    inner = patched.get_model_object('diffusion_model.forward')

    def forward(*args, **kwargs):
        kept = []

        def keep(*a, **k):
            kept.append(inner(*a, **k))
            return kept[0]
        head.last = head.around(keep)(*args, **kwargs)
        # An ordinary sampler gets the mean, in the shape it knows.
        mean = head.mean_of(head.last)
        return mean if torch.is_tensor(kept[0]) else type(kept[0])([mean, *kept[0][1:]])
    patched.add_object_patch('diffusion_model.forward', forward)
    return patched, head


def make_sampler(settings, schedule, temperature):
    fold, components = settings['fold'], settings['components']

    @torch.no_grad()
    def sample(model, x, sigmas, extra_args=None, callback=None, disable=None):
        base = model.inner_model.inner_model
        sampling = base.model_sampling
        head = next((m for m in base.diffusion_model.modules() if isinstance(m, MixtureHead)), None)
        if head is None:
            raise ValueError('Turbo GMFlow: connect the MODEL output of the node to the guider, not the model it was given')
        x = x.float()
        # A model of videos with sound has both in one tensor, the video first. The sound takes the steps of Euler.
        shapes = getattr(base, 'latent_shapes', None) or []

        def streams(packed):
            return comfy.utils.unpack_latents(packed, shapes) if len(shapes) > 1 else [packed]
        scales = [_scales(sampling, sigma, x) for sigma in sigmas]
        shares = [b / (a + b) for a, b in scales]
        positions = [schedule.position(share) for share in shares]
        steps = len(sigmas) - 1
        heat = settings.get('policy_temperature') if temperature < 0 else temperature
        if heat is None:
            heat = temperature_for(steps)
        for step in trange(steps, disable=disable):
            sigma = sigmas[step]
            head.last = None
            denoised = model(x, sigma * x.new_ones(len(x)), **(extra_args or {}))
            raw, head.last = head.last, None
            pixels, *others = streams(x)
            if raw is None or raw.shape[0] != pixels.shape[0] or raw.shape[2:] != pixels.shape[1:]:
                raise ValueError('Turbo GMFlow needs one forward for each step: cfg 1 and one conditioning, without areas, masks '
                                 'or a second model')
            raw = raw.to(x.device)
            a, b = scales[step]
            policy = mixture_of(raw, components, lambda y: y, lambda y: sampling.calculate_denoised(sigma, y, pixels),
                                pixels / (a + b), shares[step], fold)
            if step + 1 < steps:
                policy = policy.cooled(heat)
            z = policy.follow(policy.z, substeps(*positions[step:step + 2], schedule.share, settings['policy_substeps']))
            if callback is not None:
                callback({'x': x, 'i': step, 'sigma': sigma, 'sigma_hat': sigma, 'denoised': denoised})
            following = unfolded(z, fold, back=True) * sum(scales[step + 1])
            if others:
                others = [y + (y - clean) / sigma * (sigmas[step + 1] - sigma) for y, clean in zip(others, streams(denoised)[1:])]
                following, _ = comfy.utils.pack_latents([following, *others])
            x = following
        return x
    return comfy.samplers.KSAMPLER(sample)


class TurboGMFlow:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'model': ('MODEL', {'tooltip': 'The base model, with the LoRA of the same run on it if it trained one.'}),
            'turbo_head': (folder_paths.get_filename_list('loras'), {'tooltip': 'turbo_head.safetensors of the saved model.'}),
            'steps': ('INT', {'default': 0, 'min': 0, 'max': 100, 'tooltip': '0: as trained.'}),
            'shift': ('FLOAT', {'default': 0.0, 'min': 0.0, 'max': 100.0, 'step': 0.01, 'tooltip': '0: as trained.'}),
            'temperature': ('FLOAT', {'default': -1.0, 'min': -1.0, 'max': 1.0, 'step': 0.05,
                                      'tooltip': '-1: as in the previews of the training. Lower is sharper.'}),
        }}

    RETURN_TYPES = ('MODEL', 'SAMPLER', 'SIGMAS')
    FUNCTION = 'load'
    CATEGORY = 'sampling/custom_sampling'
    DESCRIPTION = ("The output layer, sampler and noise levels of a few-step model trained with [turbo] policy = 'gmflow'. Use them "
                   'with SamplerCustomAdvanced and BasicGuider.')

    def load(self, model, turbo_head, steps, shift, temperature):
        with safe_open(folder_paths.get_full_path_or_raise('loras', turbo_head), 'pt') as f:
            settings = json.loads((f.metadata() or {}).get('turbo', '{}'))
            state = {key: f.get_tensor(key) for key in f.keys()}
        if 'head_comfy' not in settings:
            raise ValueError(f'{turbo_head} is not the turbo_head.safetensors of a run with [turbo] policy = "gmflow"')
        patched, _ = put_head(model, state, settings)
        schedule = Schedule(settings, shift)
        if steps in (0, settings['steps']) and not shift:
            shares = settings['shares']
        else:
            shares = [schedule.share(p) for p in grid(steps or settings['steps'], settings['final_step_scale'])]
        return patched, make_sampler(settings, schedule, temperature), sigmas_of(patched.get_model_object('model_sampling'), shares)


def sigmas_of(sampling, shares):
    """ComfyUI's sigmas for these shares of noise and the 0 after them."""
    probe = torch.tensor(0.5)
    a, b = _scales(sampling, probe, torch.zeros(1, 1))
    # Of a flow model it is the share itself; of the others the noise beside a whole picture.
    return torch.tensor([*(s if abs(a + b - 1) < 1e-3 else s / (1 - s) for s in shares), 0.0])


NODE_CLASS_MAPPINGS = {'TurboGMFlow': TurboGMFlow}
NODE_DISPLAY_NAME_MAPPINGS = {'TurboGMFlow': 'Turbo GMFlow (pi-Flow)'}
