"""The rows of one micro batch of a [turbo] run: their conditioning, their noise and the model's numbers for them.

Unlike an [rl] rollout, every row has a prompt of its own. Its noise depends on the run's seed and the row's number, not on how
many GPUs or pipeline stages there are."""

import contextlib

import torch

from utils.preview import _replaced
from utils.rl.sampler import generator


class Rows:
    """item: what RowLoader gives. number: the micro batch's, over all replicas and steps. settings: turbo_settings()."""

    def __init__(self, model, item, schedule, settings, number, seed):
        self.model = model
        self.schedule = schedule
        self.settings = settings
        self.number, self.seed = number, seed
        # Whether a NaN goes on to the loss, for the optimizer step to be left out, or ends the run here.
        self.lets_nan_pass = False
        self.size, self.edits = item['size'], item['edits']
        self.mask = item['batch'].get('mask')
        batches = {'cond': {**item['batch'], 'mask': None}, 'uncond': {**item['null'], 'mask': None}}
        self.denoiser = schedule.denoiser(batches)
        self.shape = tuple(self.denoiser.like.shape)

    def __len__(self):
        return self.shape[0]

    def conditioning(self, guidance=None):
        """Context for making the layers' inputs with this value of an embedded guidance; None: the few-step model's."""
        config = getattr(self.model, 'model_config', None)
        guidance = self.settings.get('guidance') if guidance is None else guidance
        if 'guidance' not in self.settings or guidance is None or not isinstance(config, dict):
            return contextlib.nullcontext()
        return _replaced(config, {self.model.preview_guidance_key: guidance})

    def noise(self, kind, *key):
        """Unit noise in the layout of the latents, float32."""
        return torch.stack([torch.randn(self.shape[1:], generator=generator(self.seed, kind, self.number, row, *key))
                            for row in range(len(self))])

    def draw(self, kind, *key):
        """One number from 0 to 1 for the whole micro batch: the layers take one noise level per forward here."""
        return float(torch.rand((), generator=generator(self.seed, kind, self.number, *key), dtype=torch.float64))

    def features(self, x, quantile, guidance=None, conditioning='cond'):
        with self.conditioning(guidance):
            return self.denoiser.features(x, quantile, conditioning)

    def predict_raw(self, run, x, quantile, step, branch='cond', conditioning='cond', guidance=None):
        """What the layers give for the states x, as they lay it out."""
        prediction = run(self.features(x, quantile, guidance, conditioning), branch, step, branch == 'cond')
        if not self.lets_nan_pass and not torch.isfinite(prediction).all():
            raise FloatingPointError(f'the model gave NaN or inf at noise level {quantile:.3f}')
        return prediction

    def predict(self, *args, **kwargs):
        """The layers' prediction for the states x, in the layout of the latents."""
        return self.denoiser.unpack(self.predict_raw(*args, **kwargs))

    def rollout(self, run, last, first=0):
        """The few-step model's own way from noise to step number `last`: (the state there, the clean images it predicts from
        it, every state on the way as (x, x0, n)). A model that does not have the levels before step `first` starts there, from
        noised pictures of the dataset."""
        schedule, visited = self.schedule, []
        x = schedule.levels[first].b * self.noise('start')
        if first:
            x = x + schedule.levels[first].a * self.clean()
        for step in range(first, last + 1):
            level = schedule.levels[step]
            y = self.predict(run, x, schedule.quantiles[step], step)
            x0, n = level.split(x, y)
            visited.append((x, x0, n))
            if step < last:
                if self.settings['sampler'] == 'lcm':
                    n = self.noise('step', step)
                x = level.a_next * x0 + level.b_next * n
        return x, x0, visited

    def noised(self, x0, noise, share):
        """(quantile, level, state) of clean images at a share of noise."""
        quantile, level = self.schedule.at(self.denoiser, share)
        return quantile, level, level.a * x0 + level.b * noise

    def target(self, x0, noise, level):
        """What the layers should predict there, in the layout they are trained in."""
        return self.denoiser.pack(level.c * x0 + level.d * noise)

    def guided(self, run, x, quantile, share, scale, guidance=None):
        """(the prediction for the prompt, the guided one) of the teacher, as the model's own sampler guides at this noise
        level."""
        schedule = self.schedule
        step, plain = schedule.step_of(share), {}

        def predict(branch, conditioning='cond'):
            y = self.predict(run, x, quantile, step, branch, conditioning, guidance)
            if branch == 'cond':
                plain['cond'] = y
            return y
        from utils.turbo.schedule import sample_for
        sample = sample_for({**self.settings, 'cfg': scale}, self.size)
        guided = self.model.preview_guidance(predict, schedule.place(share), 1, sample)
        return plain['cond'], guided

    def order(self):
        """For every element of the latents, where it stands in the flattened prediction."""
        like = self.denoiser.pack(self.denoiser.like)
        index = torch.arange(like.numel()).reshape(like.shape)
        # In two parts, which float32 holds exactly.
        low, high = (self.denoiser.unpack(part.float()).round().long() for part in (index % 4096, index // 4096))
        return low + 4096 * high, torch.tensor(like.shape)

    def clean(self):
        return self.denoiser.clean()
