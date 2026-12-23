"""[turbo] method = 'piflow' with policy = 'gmflow': the output layer that gives a mixture of Gaussians, put into a model, and
the training and the sampling with it. The policy itself is in tools/comfyui_turbo_gmflow/gmflow.py, which ComfyUI runs too."""

import contextlib
import json
from pathlib import Path

import torch

from tools.comfyui_turbo_gmflow.gmflow import (
    WINDOW, MixtureHead, mixture_of, pixel_groups, put_in_place, resolve, substeps, temperature_for, unfolded)
from utils.common import is_main_process
from utils.rl.sampler import generator
from utils.turbo.losses import GMFLOW, _marked

# What its tensors are called among those of a saved model, which has them in a file of their own.
PREFIX = 'turbo_head.'
FILE = 'turbo_head.safetensors'


def install(model, table, existing=None):
    """Replace the model's output layer, before its pipeline layers are made. existing: [adapter] init_from_existing, whose
    folder has the layer of the run before if that trained one."""
    root = getattr(model, model.teacher_denoiser_attrs[0])
    path, modulation = model.turbo_head
    original = resolve(root, path)
    if modulation is not None:
        modulation = resolve(root, modulation)
    head = MixtureHead(original, table['components'], model.turbo_head_pixels, modulation,
                       model.turbo_head_pixels_first)
    head.spread(generator=generator(table['seed'], 'components'))
    if existing and (file := beside(existing)).is_file():
        take_existing(head, file)
    head.to(original.weight.device)
    for p in original.parameters():
        p.requires_grad_(False)
    put_in_place(root, path, head)
    for name, p in head.tensors().items():
        p.original_name = PREFIX + name
        p.requires_grad_(True)
    model.turbo_mixture = head
    if is_main_process():
        count = sum(p.numel() for p in head.tensors().values())
        print(f'[turbo] the output layer {path} now gives {table["components"]} components for each pixel of the latents: '
              f'{count / 1e6:.1f} M weights that are trained along')
    return head


def beside(existing):
    """Where the output layer of the run that saved this adapter is, if it had one."""
    folder = Path(existing)
    return (folder if folder.is_dir() else folder.parent) / FILE


def take_existing(head, file):
    import safetensors.torch
    state, own = safetensors.torch.load_file(file), head.tensors()
    if {key: value.shape for key, value in state.items()} != {key: p.shape for key, p in own.items()}:
        with safetensors.safe_open(file, 'pt') as f:
            count = json.loads((f.metadata() or {}).get('turbo', '{}')).get('components')
        raise ValueError(f'[turbo] {file} does not fit: it has {count} components for each pixel, this run {head.components} '
                         '([turbo] components), or it is of another model')
    with torch.no_grad():
        for key, value in state.items():
            own[key].copy_(value)
    if is_main_process():
        print(f'[turbo] the output layer goes on from {file}')


def wrap(head, layers):
    """The pipeline layer that holds the output layer is the last one."""
    last = layers[-1]
    if not any(module is head for module in last.modules()):
        raise ValueError(f'[turbo] policy = "gmflow": {type(last).__name__}, the last layer, does not hold the output layer')
    last.forward = head.around(last.forward)


@contextlib.contextmanager
def mode(model, name):
    """The forwards inside give this (MixtureHead.mode). Without such an output layer nothing changes."""
    head = getattr(model, 'turbo_mixture', None)
    if head is None:
        yield
        return
    before, head.mode = head.mode, name
    try:
        yield
    finally:
        head.mode = before


def policy_of(raw, x, level, unpack, components, fold):
    """raw: what the layers gave in the mode 'mixture' for the states x."""
    return mixture_of(raw, components, unpack, lambda y: level.split(x, y)[0], x / (level.a + level.b), level.s, fold)


def check_groups(rows, run, head, fold):
    """Whether the channels of the output layer are for the pixels the model says, from a forward in the mode 'channels'."""
    channels = rows.predict(run, rows.noise('start'), rows.schedule.quantiles[0], 0)
    if not torch.isfinite(channels).all():
        raise FloatingPointError('the model gives NaN or inf before its first step')
    found = pixel_groups(unfolded(channels.abs().round().long() - 1, fold), head.width)
    if not torch.equal(found, head.groups.cpu()):
        raise ValueError(f"[turbo] policy = 'gmflow': {rows.model.name} lays its output out in another order than expected; use "
                         "policy = 'stock'")


def walk(rows, run, steps, table, count, fold):
    """The few-step model's own way from noise, through the policy of each step. Returns for each step (the state it starts
    from, the shares and the states [count of (shares of the window, z)] its policy visits on the way)."""
    schedule, positions, visited = rows.schedule, positions_of(rows.schedule), []
    total, components = table['policy_substeps'], table['components']
    first = steps[0]
    x = schedule.levels[first].b * rows.noise('start')
    if first:
        x = x + schedule.levels[first].a * rows.clean()
    for step in steps:
        level, here, end = schedule.levels[step], positions[step], positions[step + 1]
        raw = rows.predict_raw(run, x, schedule.quantiles[step], step)
        policy = policy_of(raw, x, level, rows.denoiser.unpack, components, fold)
        if table['policy_dropout']:
            keep = torch.stack([torch.rand(components, generator=generator(rows.seed, 'components', rows.number, row, step))
                                for row in range(len(rows))]) >= table['policy_dropout']
            policy = policy.dropped(keep)
        window = min(WINDOW / total, (here - end) / 2)
        places = sorted(rows.draw('query', step, i) for i in range(count))
        z, at, states = policy.z, here, []
        for place in places:
            there = here + (end + window - here) * place
            z = policy.follow(z, substeps(at, there, schedule.share, total))
            at = there
            shares = [schedule.share(there - window * i / WINDOW) for i in range(WINDOW + 1)]
            states.append((shares, z))
        visited.append((x, step, states, here - end))
        if step + 1 < len(schedule):
            z = policy.follow(z, substeps(at, end, schedule.share, total))
            x = unfolded(z, fold, back=True) * (level.a_next + level.b_next)
    return visited


def positions_of(schedule):
    """Where the steps start on the way from 1 to 0, and the end."""
    return [*(schedule.position(share) for share in schedule.shares), 0.0]


def label(rows, x, level, states, targets, weight, fold):
    """states: walk()'s of one step. targets: the teacher's velocity at each. Everything unfolded."""
    order, shape = rows.order()
    numbers = torch.tensor([level.a, level.b, level.c, level.d, weight, fold], dtype=torch.float64)
    shares = torch.tensor([s for s, _ in states], dtype=torch.float64)
    return _marked(GMFLOW, x, numbers, shares, torch.stack([z for _, z in states]), torch.stack(targets), order, shape)


class MixtureLoss:
    """The mean square of what is between the policy's velocity, averaged over a short way from each state it visits, and the
    teacher's there."""

    def __init__(self, components):
        self.components = components

    def __call__(self, output, rest, note):
        from utils.model_teacher import fit_trailing_dim
        from utils.rl.objectives import Level
        x, numbers, shares, states, targets, order, shape = [t.to(output.device) for t in rest]
        *level, weight, fold = numbers.tolist()
        like = torch.empty(tuple(shape.tolist()), device='meta')
        order = order.flatten()

        def unpack(y):
            return fit_trailing_dim(y, like).float().flatten()[order].reshape(x.shape)
        policy = policy_of(output, x, Level(*level), unpack, self.components, int(fold))
        loss = 0.0
        for way, z, target in zip(shares.tolist(), states, targets):
            velocity = (z - policy.follow(z, way)) / (way[0] - way[-1])
            loss = loss + (velocity - target).square().mean() / len(states)
        note('teacher_gap', loss.detach().sqrt(), 1)
        return weight * loss


def sample_mixture(model, sample, run):
    """The clean latents of a [preview] sample; run as in utils.preview.denoise."""
    from utils.turbo.schedule import Schedule
    denoiser = model.rl_denoiser(sample.batches)
    schedule = Schedule(model, sample, denoiser)
    fold, settings = model.turbo_head_unfold, sample.settings
    positions, temperature = positions_of(schedule), settings['policy_temperature']
    if temperature is None:
        temperature = temperature_for(len(schedule))
    x = schedule.levels[0].b * torch.randn(denoiser.like.shape, generator=torch.Generator().manual_seed(sample['seed']))
    for step, (quantile, level) in enumerate(zip(schedule.quantiles, schedule.levels)):
        raw = run(denoiser.features(x, quantile, 'cond'), 'cond', step)
        policy = policy_of(raw, x, level, denoiser.unpack, settings['components'], fold)
        last = step + 1 == len(schedule)
        if not last:
            policy = policy.cooled(temperature)
        z = policy.follow(policy.z, substeps(positions[step], positions[step + 1], schedule.share, settings['policy_substeps']))
        x = unfolded(z, fold, back=True)
        if not last:
            x = x * (level.a_next + level.b_next)
    return x


def write_head(path, tensors, model, table, recipe, curve):
    """The output layer as the ComfyUI node reads it."""
    import safetensors.torch
    settings = {
        **{key: recipe[key] for key in ('steps', 'shift', 'model')}, 'shares': recipe['sigmas'],
        **{key: table[key] for key in ('components', 'policy_substeps', 'final_step_scale', 'policy_temperature')},
        'head_comfy': model.turbo_head_comfy or model.turbo_head, 'pixels': model.turbo_head_pixels,
        'pixels_first': model.turbo_head_pixels_first, 'fold': model.turbo_head_unfold}
    if settings['shift'] is None:
        settings['curve'] = curve
    safetensors.torch.save_file({key: value.contiguous() for key, value in tensors.items()}, path,
                                metadata={'format': 'pt', 'turbo': json.dumps(settings)})
