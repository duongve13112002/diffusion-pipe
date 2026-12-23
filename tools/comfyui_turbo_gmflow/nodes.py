import contextlib
import json

import torch
from tqdm.auto import trange

import comfy.samplers
import comfy.utils
import folder_paths
from comfy.patcher_extension import WrappersMP

try:
    from comfy import model_prefetch
except ImportError:
    model_prefetch = None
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


KEY = 'turbo_gmflow'


@contextlib.contextmanager
def without_memory_graph():
    """Some of ComfyUI's models make a forward in memory that is used again right after it, and copy the output out in the number
    format of the input. The mixture has to outlive the forward, and passes through the output with more digits."""
    before = getattr(model_prefetch, 'malloc_graph_enabled', None)
    if before is None:
        yield
        return
    model_prefetch.malloc_graph_enabled = lambda device: False
    try:
        yield
    finally:
        model_prefetch.malloc_graph_enabled = before


class Forwards:
    """The output layer of the file in the place of the model's own during a forward. ComfyUI's ways to change a model stay out of
    it: they keep parts of a module that is put into a model for the next run, and leave its weights where they are."""

    def __init__(self, network, state, settings):
        self.path, self.modulation = settings['head_comfy']
        layer = resolve(network, self.path)
        try:
            self.head = MixtureHead.of_file(state, layer, settings['components'], settings['pixels'], settings['pixels_first'])
        except ValueError as error:
            raise ValueError(f'Turbo GMFlow: turbo_head is not of this model: {error}') from None
        self.head.mode = 'mixture'
        self.mixtures = []

    def __call__(self, executor, *args, **kwargs):
        """A wrapper of ComfyUI's apply_model."""
        network, head = executor.class_obj.diffusion_model, self.head

        def output_layer(module, args, output):
            return head.to(args[0].device)(args[0])

        def whole(module, args, kwargs, output):
            mixture = head.around(lambda: output)()
            self.mixtures.append(mixture)
            # An ordinary sampler gets the mean, in the shape it knows.
            mean = head.mean_of(mixture)
            return mean if torch.is_tensor(output) else type(output)([mean, *output[1:]])
        hooks = [resolve(network, self.path).register_forward_hook(output_layer),
                 network.register_forward_hook(whole, with_kwargs=True)]
        if self.modulation is not None:
            hooks.append(resolve(network, self.modulation).register_forward_pre_hook(lambda module, args: head.watch(args[0])))
        try:
            with without_memory_graph():
                return executor(*args, **kwargs)
        finally:
            for hook in hooks:
                hook.remove()
            # Of an ordinary sampler nobody takes them.
            del self.mixtures[:-2]


def put_head(model, state, settings):
    """A clone of the ComfyUI model that gives the mixture of the file. Returns it and its Forwards."""
    if model.get_wrappers(WrappersMP.APPLY_MODEL, KEY):
        raise ValueError('Turbo GMFlow: this model has been through such a node already')
    patched = model.clone()
    forwards = Forwards(patched.model.diffusion_model, state, settings)
    patched.add_wrapper_with_key(WrappersMP.APPLY_MODEL, KEY, forwards)
    return patched, forwards


def make_sampler(settings, schedule, temperature, forwards, total):
    """total: the steps from noise to picture, of which the sampler may be given a part."""
    fold, components = settings['fold'], settings['components']

    @torch.no_grad()
    def sample(model, x, sigmas, extra_args=None, callback=None, disable=None):
        base = model.inner_model.inner_model
        sampling = base.model_sampling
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
            heat = temperature_for(total)
        for step in trange(steps, disable=disable):
            sigma = sigmas[step]
            forwards.mixtures.clear()
            denoised = model(x, sigma * x.new_ones(len(x)), **(extra_args or {}))
            if not forwards.mixtures:
                raise ValueError('Turbo GMFlow: connect the MODEL output of the node to the guider, not the model it was given')
            raw, *more = forwards.mixtures
            pixels, *others = streams(x)
            if more or raw.shape[0] != pixels.shape[0] or raw.shape[2:] != pixels.shape[1:]:
                raise ValueError('Turbo GMFlow needs one forward for each step: cfg 1 and one conditioning, without areas, masks '
                                 'or a second model')
            raw = raw.to(x.device)
            a, b = scales[step]
            policy = mixture_of(raw, components, lambda y: y, lambda y: sampling.calculate_denoised(sigma, y, pixels),
                                pixels / (a + b), shares[step], fold)
            # Not the last one, which may be another model's (SplitSigmas).
            if sigmas[step + 1] > 0:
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
            'model': ('MODEL', {'tooltip': 'The base model, with the LoRA of the same run on it if it trained one. What another LoRA '
                                          'changes in the last layer has no effect.'}),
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
        patched, forwards = put_head(model, state, settings)
        schedule = Schedule(settings, shift)
        if steps in (0, settings['steps']) and not shift:
            shares = settings['shares']
        else:
            shares = [schedule.share(p) for p in grid(steps or settings['steps'], settings['final_step_scale'])]
        return patched, make_sampler(settings, schedule, temperature, forwards, len(shares)), sigmas_of(
            patched.get_model_object('model_sampling'), shares)


def sigmas_of(sampling, shares):
    """ComfyUI's sigmas for these shares of noise and the 0 after them."""
    probe = torch.tensor(0.5)
    a, b = _scales(sampling, probe, torch.zeros(1, 1))
    # Of a flow model it is the share itself; of the others the noise beside a whole picture, without an end at a share of 1.
    return torch.tensor([*(s if abs(a + b - 1) < 1e-3 else s / (1 - min(s, 0.9999)) for s in shares), 0.0])


NODE_CLASS_MAPPINGS = {'TurboGMFlow': TurboGMFlow}
NODE_DISPLAY_NAME_MAPPINGS = {'TurboGMFlow': 'Turbo GMFlow (pi-Flow)'}
