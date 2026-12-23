"""A reward without a judge: how much better the model itself predicts an image when it is told the image's own prompt.

Noise is added to a finished image and the model has to take it out twice, once with the prompt and once with an empty one.
If the prompt helps a lot, the image shows what the prompt says; if it helps no more than an empty prompt, it could be a
picture of anything. (CANDOR, arXiv 2611.25457; docs/rl.md.)"""

import math

import torch

from utils.common import warn_ignored
from utils.rl.rewards.base import Reward

FLOOR = 1e-6
# The noise shares of the paper's five sampler steps.
LEVELS = [0.79, 0.71, 0.60, 0.465, 0.28]


class Candor(Reward):
    """Its score needs the model's layers, so the rollout calls measure() while it has them, and finish() afterwards."""

    defaults = {'probes': 8, 'levels': LEVELS, 'per_level_scale': True, 'std_floor': Reward.std_floor}

    def __init__(self, table, name):
        super().__init__(table, name)
        probes, levels = table['probes'], table['levels']
        if type(probes) is not int or probes < 2 or probes % 2:
            raise ValueError(f'{name}: probes must be an even number of at least 2 (each noise is used with both signs), '
                             f'got {probes!r}')
        if not isinstance(levels, list) or not levels or not all(
                isinstance(s, (int, float)) and not isinstance(s, bool) and 0 < s < 1 for s in levels):
            raise ValueError(f'{name}: levels must be a list of noise shares between 0 and 1, got {levels!r}')
        if not isinstance(table['per_level_scale'], bool):
            raise ValueError(f'{name}: per_level_scale must be true or false, got {table["per_level_scale"]!r}')
        self.found = {}
        self.raw = float('nan')

    def forwards(self):
        """How many times one image goes through the model."""
        return 2 * self.table['probes'] * len(self.table['levels'])

    def stay_within(self, low, high):
        """For a model that knows a part of the noise levels only."""
        levels = [level for level in self.table['levels'] if low <= level <= high]
        if levels != self.table['levels']:
            levels = levels or [low + (high - low) * share for share in (0.75, 0.5, 0.25)]
            warn_ignored(f'[rl.{self.name}] levels outside {low} to {high}, which this model is not made for, ignored: using '
                         f'{", ".join(f"{level:.3g}" for level in levels)}.')
            self.table = {**self.table, 'levels': levels}

    def nothing(self, images):
        """What measure() gives for a prompt that applies_to leaves out."""
        return torch.full((images, len(self.table['levels'])), float('nan'), dtype=torch.float64)

    def measure(self, prompt, run):
        """_measure without the guidance of a guidance-distilled model, which would push both predictions the same way."""
        guidance = prompt.guidance
        try:
            if guidance is not None:
                prompt.guidance = 1.0
            return self._measure(prompt, run)
        finally:
            prompt.guidance = guidance

    def _measure(self, prompt, run):
        """float64 [images, levels] for a PromptImages whose images are made: log(error with the empty prompt) minus log(error
        with the prompt). Without gradients, under the weights that made the images."""
        images, table = prompt.images, self.table
        chunk = prompt.table['rollout_batch_size']
        result = torch.zeros(len(images), len(table['levels']), dtype=torch.float64)
        key = (prompt.shape, prompt.sample['width'], prompt.sample['height'], bool(prompt.references))
        for column, share in enumerate(table['levels']):
            if (key, share) not in self.found:
                self.found[key, share] = prompt.at_share(share)
            quantile, step = self.found[key, share]
            half = [prompt.noise('candor', range(len(images)), column, probe) for probe in range(table['probes'] // 2)]
            sums = torch.zeros(2, len(images), dtype=torch.float64)
            for noise in half:
                for sign in (1, -1):
                    for start in range(0, len(images), chunk):
                        rows = slice(start, min(start + chunk, len(images)))
                        x, target, _ = prompt.noised(images[rows], sign * noise[rows], quantile)
                        # The same state and the same noise for both: what makes an image hard cancels out.
                        for side, conditioning in enumerate(('uncond', 'cond')):
                            # Always the branch 'cond': a model that skips layers for its negative prompt must not do so here.
                            y = prompt.in_target_layout(prompt.predict(run, x, quantile, step, 'cond', conditioning), len(x))
                            sums[side, rows] += (y.double() - target.double()).square().flatten(1).mean(1)
            without, given = (sums / table['probes'] + FLOOR).log()
            result[:, column] = without - given
        if not prompt.caption.strip():
            # Both prompts were the empty one.
            result[:] = float('nan')
        return result

    def finish(self, measured, context):
        """One score per image from the [n, levels] of this replica. A collective: a level counts by the spread of its numbers
        over all replicas, so that no level rules the mean."""
        known = torch.isfinite(measured).all(1)
        values = measured[known]
        sums = torch.stack([values.sum(0), values.square().sum(0), torch.full((measured.shape[1],), float(len(values)),
                                                                              dtype=torch.float64)])
        sums = context.all_reduce(sums)
        count = sums[2].clamp(min=1)
        mean = sums[0] / count
        spread = (sums[1] / count - mean.square()).clamp(min=0).sqrt()
        self.raw = float(mean.mean()) if sums[2, 0] > 0 else float('nan')
        if self.table['per_level_scale']:
            return ((measured - mean) / spread.clamp(min=1e-8)).mean(1).float()
        return measured.mean(1).float()

    def score(self, batch):
        return batch.extra['candor']

    def metrics(self):
        return {} if math.isnan(self.raw) else {'raw': self.raw}
