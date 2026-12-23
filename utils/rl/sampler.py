"""The images of one prompt: made with the model's own sampler, step by step, and taken apart into training states.

The noise of an image depends on the run's seed, the rollout, the prompt's number and the image's, not on how many images
share a forward or how many GPUs there are."""

import contextlib
import dataclasses
import hashlib

import torch

from utils.preview import Sample, Unsupported, _replaced
from utils.rl import objectives
from utils.rl.objectives import Level


def generator(*key):
    digest = hashlib.sha256(repr(key).encode()).digest()
    return torch.Generator().manual_seed(int.from_bytes(digest[:8], 'little') >> 1)


def expand(batch, rows):
    """A batch of one row as one of `rows` equal rows. Everything a data loader collates is a tensor or a list by row."""
    wide = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            wide[key] = value.expand(rows, *value.shape[1:]).clone() if value.ndim and value.shape[0] == 1 else value
        elif isinstance(value, list) and len(value) == 1:
            wide[key] = value * rows
        else:
            wide[key] = value
    return wide


@dataclasses.dataclass
class State:
    """One noise level of a prompt's images: the states [K, ...] in the layout of the latents, what the weights of the rollout
    predicted there, and what the method needs besides."""
    quantile: float
    level: Level
    # The step of the sampler it belongs to, which picks the output head of the models that have one per step.
    step: int
    x: torch.Tensor
    # In the layout of the training target.
    y: torch.Tensor
    second: torch.Tensor | None = None
    reference: torch.Tensor | None = None


class PromptImages:
    """batch: one row of the data loader. null: the same row with the model's dropped caption. number: the prompt's, over all
    replicas and rollouts."""

    def __init__(self, model, batch, null, size, settings, references, number, table):
        self.model = model
        self.caption = batch['caption'][0]
        self.batches = {'cond': {**batch, 'mask': None}}
        if null is not None:
            self.batches['uncond'] = {**null, 'mask': None}
        width, height, frames = size
        self.sample = Sample(self.caption, tuple(references), {**settings, 'width': width, 'height': height, 'frames': frames})
        self.references = references
        # The guidance embedding of a guidance-distilled model.
        self.guidance = settings.get('guidance')
        self.number = number
        self.table = table
        self._denoisers = {}
        self.quantiles = [model.preview_quantile(sigma) for sigma in model.preview_sigmas(self.sample)]
        numbers = [self.denoiser(1).level(q) for q in self.quantiles]
        shares = [b / (a + b) for a, b, _, _ in numbers]
        if any(later >= earlier for earlier, later in zip(shares, shares[1:])):
            raise Unsupported(f'{model.name}: its noise levels do not fall from step to step')
        self.levels = [Level(*here, *(after[:2] if after else (1.0, 0.0)))
                       for here, after in zip(numbers, [*numbers[1:], None])]
        # The clean states of the images made, and the training states by noise level.
        self.images = None
        self.states = []

    def conditioning(self):
        """Context for making the layers' inputs."""
        config = getattr(self.model, 'model_config', None)
        if self.guidance is None or not isinstance(config, dict):
            return contextlib.nullcontext()
        return _replaced(config, {self.model.preview_guidance_key: self.guidance})

    def denoiser(self, rows):
        if rows not in self._denoisers:
            self._denoisers[rows] = self.model.rl_denoiser({name: expand(batch, rows) for name, batch in self.batches.items()})
        return self._denoisers[rows]

    def forget(self):
        """The denoisers hold copies of the text embeddings for every row."""
        self._denoisers = {}

    @property
    def shape(self):
        return tuple(self.denoiser(1).like.shape[1:])

    def noise(self, kind, images, *key, shared=False):
        """Unit noise for the images of these numbers, float32 [n, ...]. `shared`: the same for all of them."""
        return torch.stack([torch.randn(self.shape, generator=generator(self.table['seed'], kind, self.number,
                                                                        None if shared else i, *key)) for i in images])

    def _chunks(self, count):
        size = self.table['rollout_batch_size']
        return [range(start, min(start + size, count)) for start in range(0, count, size)]

    def predict(self, run, x, quantile, step, branch='cond', conditioning='cond', fresh=True):
        """The layers' prediction for states at a noise level, as the layers return it."""
        with self.conditioning():
            features = self.denoiser(len(x)).features(x, quantile, conditioning)
        prediction = run(features, branch, step, fresh)
        if not torch.isfinite(prediction).all():
            raise FloatingPointError(f'the model gave NaN or inf at noise level {quantile:.3f}')
        return prediction

    def in_target_layout(self, prediction, rows):
        from utils.model_teacher import fit_trailing_dim
        target = self.denoiser(rows).pack(self.denoiser(rows).like)
        return fit_trailing_dim(prediction, target).to(torch.float32)

    def make(self, run, count, keep=(), drawn=()):
        """`count` images. The states of the steps in `keep` stay as training states; the steps in `drawn` draw noise anew
        (grpo), and keep it."""
        images, kept = [], {step: [] for step in keep}
        for chunk in self._chunks(count):
            x = self.levels[0].b * self.noise('start', chunk, shared=self.table['method'] == 'grpo')
            denoiser = self.denoiser(len(chunk))
            for step, (quantile, level) in enumerate(zip(self.quantiles, self.levels)):
                plain = {}

                def predict(branch, conditioning='cond'):
                    raw = self.predict(run, x, quantile, step, branch, conditioning, fresh=step == 0 and branch == 'cond')
                    if branch == 'cond':
                        plain['cond'] = raw
                    return denoiser.unpack(raw)

                # Without guidance not even the one a model has besides cfg: the weights are trained for what they predict.
                guided = predict('cond') if self.sample['cfg'] == 1 else self.model.preview_guidance(
                    predict, step, len(self.levels), self.sample)
                noise = self.noise('step', chunk, step) if step in drawn else None
                if step in kept:
                    y = self.in_target_layout(plain['cond'], len(chunk))
                    kept[step].append((x, y, None if noise is None else denoiser.pack(noise)))
                x = objectives.step(level, x, guided, noise)
            images.append(x)
        self.images = torch.cat(images)
        for step, parts in kept.items():
            x, y, noise = zip(*parts)
            self.states.append(State(self.quantiles[step], self.levels[step], step, torch.cat(x), torch.cat(y),
                                     None if noise[0] is None else torch.cat(noise)))
        return self.images

    def noised(self, clean, noise, quantile):
        """(states, targets) of clean states at a noise level."""
        level = Level(*self.denoiser(1).level(quantile))
        denoiser = self.denoiser(len(clean))
        return level.a * clean + level.b * noise, denoiser.pack(level.c * clean + level.d * noise), level

    def add_noised(self, run, clean, noise, quantile, step):
        """A training state from clean states that get noise again, with the target as its second tensor."""
        x, target, level = self.noised(clean, noise, quantile)
        y = torch.cat([self.in_target_layout(self.predict(run, x[c.start:c.stop], quantile, step), len(c))
                       for c in self._chunks(len(x))])
        self.states.append(State(quantile, level, step, x, y, target))

    def real(self):
        """The dataset's own image of this prompt as a clean state [1, ...]."""
        return self.denoiser(1).clean()

    def add_reference(self, run):
        """What other weights predict at every training state."""
        for state in self.states:
            state.reference = torch.cat([
                self.in_target_layout(self.predict(run, state.x[c.start:c.stop], state.quantile, state.step), len(c))
                for c in self._chunks(len(state.x))])

    def between(self, position):
        """(quantile, step) of a point of the schedule: 0 is its first noise level, 1.5 halfway from the second to the third."""
        sigmas = self.model.preview_sigmas(self.sample)
        step = min(int(position), len(sigmas) - 1)
        share = position - step
        if share <= 0 or step + 1 >= len(sigmas):
            return self.quantiles[step], step
        return self.model.preview_quantile(float(sigmas[step]) * (1 - share) + float(sigmas[step + 1]) * share), step

    def at_share(self, share):
        """(quantile, step) of the noise level where noise makes up this share of the state, found by bisection."""
        low, high = 0.0, 1.0 - 1e-6
        denoiser = self.denoiser(1)

        def noise_share(quantile):
            a, b, _, _ = denoiser.level(quantile)
            return b / (a + b)
        for _ in range(12):
            middle = (low + high) / 2
            if noise_share(middle) < share:
                low = middle
            else:
                high = middle
        quantile = (low + high) / 2
        # The step of the sampler that starts at or above it.
        return quantile, max(sum(level.s >= share - 1e-4 for level in self.levels) - 1, 0)
