"""The noise levels of a few-step model for one picture size, and the way between a share of noise and the number a model's
prepare_inputs takes for it."""

import bisect
import dataclasses

from utils.preview import Sample, Unsupported, flow_sigmas, noise_share, quantile_at_share, step_quantiles
from utils.rl.objectives import Level

# The points a noise level is looked up between, for a model whose timestep_quantile is not the share of noise itself.
POINTS = 64
# How finely the model's own sampler is taken to be, where it has a schedule instead of a shift.
SAMPLER_STEPS = 20
# The least and the greatest position a noise level is drawn at.
FIRST, LAST = 0.02, 0.98


def shifted(position, shift):
    return shift * position / (1 + (shift - 1) * position)


def shift_of(model, sample):
    """The shift of the few steps, which the sample's settings have afterwards; None for a model with a schedule instead."""
    if 'shift' in sample.settings and sample['shift'] is None:
        sample.settings['shift'] = model.turbo_shift(sample)
    return sample.settings.get('shift')


def _between(x, xs, ys):
    """Linear interpolation; xs rise."""
    i = min(max(bisect.bisect_right(xs, x), 1), len(xs) - 1)
    if xs[i] == xs[i - 1]:
        return ys[i]
    share = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
    return ys[i - 1] + min(max(share, 0.0), 1.0) * (ys[i] - ys[i - 1])


def long_schedule(model, sample):
    """The noise levels of the model's own sampler with many steps, for a sample's size."""
    return model.turbo_sigmas(dataclasses.replace(sample, settings={**sample.settings, 'steps': SAMPLER_STEPS, 'sigmas': None}))


def curve_of(shares):
    return [i / len(shares) for i in range(len(shares) + 1)], [0.0, *map(float, reversed(shares))]


class Schedule:
    """quantiles, levels: the steps of the few-step model. share(position) gives the noise level at a position 0..1 of the
    model's usual sampler, which a uniform draw is turned into a training level with, and position(share) goes back.
    noise_shift: another shift for these draws."""

    def __init__(self, model, sample, denoiser, noise_shift=None):
        self.model = model
        self.quantiles = step_quantiles(model, sample, denoiser)
        numbers = [denoiser.level(q) for q in self.quantiles]
        self.shares = [noise_share(denoiser, q) for q in self.quantiles]
        if any(later >= earlier for earlier, later in zip(self.shares, self.shares[1:])):
            raise Unsupported(f'{model.name}: its noise levels do not fall from step to step '
                              f'({", ".join(f"{s:.4g}" for s in self.shares)}): change [turbo] sigmas, steps or shift')
        self.levels = [Level(*here, *(after[:2] if after else (1.0, 0.0)))
                       for here, after in zip(numbers, [*numbers[1:], None])]
        self._sampler_shift = shift_of(model, sample)
        self.shift = noise_shift or self._sampler_shift
        self._curve = None if self._sampler_shift is not None else self._own_curve(sample, denoiser)
        self._table = self._quantile_table(denoiser)
        self._known = dict(denoiser._levels) if hasattr(denoiser, '_levels') else {}

    def __len__(self):
        return len(self.levels)

    def numbers(self):
        """What a sampler elsewhere needs of it."""
        return {'shares': [float(s) for s in self.shares], 'curve': self._curve}

    def _own_curve(self, sample, denoiser):
        model, sigmas = self.model, long_schedule(self.model, sample)
        if len(sigmas) != SAMPLER_STEPS:
            # Its grid is a part of the weights.
            sigmas = flow_sigmas(SAMPLER_STEPS, 3.0)
        quantiles = [model.preview_quantile(s) for s in sigmas]
        shares = [noise_share(denoiser, q) for q in quantiles]
        return curve_of(shares)

    def _quantile_table(self, denoiser):
        if all(abs(noise_share(denoiser, q) - q) < 1e-5 for q in (0.125, 0.5, 0.875)):
            return None
        # At 0 the target of a model that predicts the image itself has nothing of the noise.
        quantiles = [min(max(i / POINTS, 1e-4), 1 - 1e-6) for i in range(POINTS + 1)]
        shares = [noise_share(denoiser, q) for q in quantiles]
        if any(b <= a for a, b in zip(shares, shares[1:])):
            raise Unsupported(f'{self.model.name}: more noise does not follow from a larger timestep_quantile')
        return shares, quantiles

    def share(self, position):
        if self.shift is not None:
            return shifted(position, self.shift)
        return _between(position, *self._curve)

    def position(self, share):
        return self._position(share, self.shift)

    def place(self, share):
        """Where this level lies between the start (0) and the end (1) of the model's usual sampler."""
        return 1 - self._position(share, self._sampler_shift)

    def _position(self, share, shift):
        if shift is not None:
            return share / (shift - (shift - 1) * share)
        positions, shares = self._curve
        return _between(share, shares, positions)

    def denoiser(self, batches):
        """The model's denoiser for these rows, which knows the numbers of the steps already."""
        denoiser = self.model.rl_denoiser(batches)
        if hasattr(denoiser, '_levels'):
            denoiser._levels = dict(self._known)
        return denoiser

    def at(self, denoiser, share):
        """(timestep_quantile, Level) at this share of noise, or very near it: the Level is that of the quantile."""
        quantile = share if self._table is None else _between(share, *self._table)
        return quantile, Level(*denoiser.level(quantile))

    def exactly_at(self, denoiser, share):
        quantile = quantile_at_share(denoiser, share)
        return quantile, Level(*denoiser.level(quantile))

    def step_of(self, share):
        """The step of the few-step sampler whose noise level is this one or the next above."""
        return max(sum(s >= share - 1e-4 for s in self.shares) - 1, 0)


def sample_for(settings, size, references=()):
    width, height, frames = size
    return Sample('', tuple(references), {**settings, 'width': width, 'height': height, 'frames': frames})
