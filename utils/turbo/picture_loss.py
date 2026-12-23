"""The loss of [turbo] method = 'pfm': the picture that one step of the model gives, decoded and compared with the decoded picture
of the dataset. On the last pipeline stage, whose GPU holds the VAE and the networks that compare.

The gradient goes from the comparison to the predicted latents piece by piece, each piece's graph freed before the next is made,
and from there to the prediction in one multiplication: y is linear in the latents."""

import torch

from utils.common import warn_ignored
from utils.rl.sampler import generator
from utils.turbo.config import METHOD_DEFAULTS
from utils.turbo.losses import PERCEPTUAL, _marked, with_gradient
from utils.turbo.schedule import sample_for

NOTHING = torch.zeros(0)
# A weight of 1 / s grows without end toward clean states.
LEAST_SHARE = 0.05


def picture_label(rows, x, x0, level, null, share, bake):
    """x: the noised states. x0: the clean ones. null: what the model predicts for them without a caption, or None. bake: how much
    of the guided prediction the prompt's own is (1 / cfg_baking). Everything in the layout of the latents."""
    order, shape = rows.order()
    width, height, frames = rows.size
    numbers = torch.tensor([level.a, level.b, level.c, level.d, share, bake], dtype=torch.float64)
    whole = torch.tensor([width, height, frames, rows.number], dtype=torch.int64)
    mask = NOTHING if rows.mask is None else rows.mask.float()
    return _marked(PERCEPTUAL, x, x0, NOTHING if null is None else null, numbers, whole, mask, order, shape)


def straight_clamp(x):
    """Clamped to -1..1, with the gradient of x itself: a pixel out of range has to find its way back."""
    return x + (x.clamp(-1, 1) - x).detach()


class PictureLoss:
    def __init__(self, table, model, device):
        from utils.turbo.decoding import checkpoint_blocks
        from utils.turbo.perceptual import Perceptual
        self.table, self.model, self.device = table, model, device
        # Whether an optimizer step with a NaN is left out, or the run ends here.
        self.skips_nan = False
        self.vae = model.turbo_vae(device)
        if self.vae is not None and table['decode_checkpoint']:
            checkpoint_blocks(model.turbo_vae_module(self.vae))
        elif self.vae is None and not table['decode_checkpoint']:
            warn_ignored(f'[turbo] decode_checkpoint ignored: {model.name} has no VAE to decode with.')
        self.perceptual = Perceptual(table, device)

    def __call__(self, output, rest, note):
        from utils.model_teacher import fit_trailing_dim
        x, x0, null, numbers, whole, mask, order, shape = [t.to(output.device) for t in rest]
        a, b, c, d, share, bake = numbers.tolist()
        width, height, frames, number = whole.tolist()
        determinant = a * d - b * c
        y = fit_trailing_dim(output, torch.empty(tuple(shape.tolist()), device='meta')).float()
        y = y.flatten()[order.flatten()].reshape(x.shape)
        mixed = y.detach() if not null.numel() else bake * y.detach() + (1 - bake) * null
        predicted = (d * x - b * mixed) / determinant
        if not torch.isfinite(predicted).all():
            # The model's own, as in any training: skip_nonfinite_steps says what happens to the step.
            return with_gradient(torch.tensor(float('nan')), y, torch.full_like(y, float('nan')))
        # Latents may drift where the decoder is blind to it, for the most part in their size, with a loss that looks fine.
        note('x0_spread', sum(float(p.std() / t.std().clamp(min=1e-6)) for p, t in zip(predicted, x0)), len(x))
        weight = 1 / max(share, LEAST_SHARE) if self.table['sigma_weight'] == 'inverse' else 1.0
        sample = sample_for({}, (width, height, frames))
        total, gradients = 0.0, []
        for row in range(len(x)):
            value, gradient = self._row(predicted[row:row + 1], x0[row:row + 1], mask[row:row + 1] if mask.numel() else None,
                                        sample, generator('pictures', number, row), note)
            total += value
            gradients.append(gradient)
        gradient = torch.cat(gradients) * (weight * bake * -b / determinant / len(x))
        return with_gradient(weight * total / len(x), y, gradient)

    def _pieces(self, latents, sample, draws):
        """[(the slices of a piece of the latents, the sample it is decoded as)]."""
        table = self.table
        # [1, C, H, W] or [1, C, F, H, W]; the states of a model of its own kind are decoded whole.
        spatial = latents.ndim >= 4
        if table['decode_crop'] and not spatial:
            warn_ignored(f"[turbo] decode_crop ignored: {self.model.name}'s pictures are decoded whole.")
        if table['decode_frames'] != METHOD_DEFAULTS['pfm']['decode_frames'] and latents.ndim != 5:
            warn_ignored(f'[turbo] decode_frames ignored: {self.model.name} has no clips.')
        pieces = []
        for _ in range(table['decode_crops']):
            region, settings = [slice(None)] * latents.ndim, dict(sample.settings)
            if spatial and table['decode_crop']:
                for axis, name in ((-2, 'height'), (-1, 'width')):
                    size = latents.shape[axis]
                    scale = settings[name] / size
                    # Whole patches of the decoders that work on 2 x 2 latents.
                    side = min(max(round(table['decode_crop'] / scale / 2) * 2, 2), size)
                    # An odd size ends in half a patch, which the last start reaches.
                    start = min(int(torch.randint((size - side + 1) // 2 + 1, (1,), generator=draws)) * 2, size - side)
                    region[axis] = slice(start, start + side)
                    settings[name] = round(side * scale)
            if latents.ndim == 5 and latents.shape[2] > table['decode_frames']:
                count = table['decode_frames']
                start = int(torch.randint(latents.shape[2] - count + 1, (1,), generator=draws))
                region[2] = slice(start, start + count)
            pieces.append((tuple(region), type(sample)('', (), settings)))
        return pieces

    def _pixels(self, latents, sample, seed):
        """[frames, 3, H, W] in -1..1, not clamped. Some decoders of LTX-Video add noise, which has to be the same for the two
        pictures."""
        with torch.random.fork_rng([latents.device] if latents.device.type == 'cuda' else []):
            torch.manual_seed(seed)
            pixels = self.model.turbo_decode(latents, self.vae, sample)
        return pixels.reshape(-1, *pixels.shape[-3:]).movedim(-1, 1).float() * 2 - 1

    def _row(self, predicted, clean, mask, sample, draws, note):
        """(the loss of one picture, its gradient with respect to the predicted latents)."""
        table = self.table
        # The mask also carries how much a sample counts for: 0 for one that only fills a batch, above 1 for the others of it.
        counts = 1.0 if mask is None else float(mask.max())
        if not counts:
            return torch.zeros((), device=predicted.device), torch.zeros_like(predicted)
        mask = None if mask is None else mask / counts
        leaf = predicted.detach().requires_grad_()
        pieces, value = self._pieces(predicted, sample, draws), 0.0
        for region, part in pieces:
            seed = int(torch.randint(2 ** 31, (1,), generator=draws))
            with torch.no_grad():
                target = self._pixels(clean[region], part, seed).clamp(-1, 1)
            views = self.perceptual.views(*target.shape[-2:], draws)
            seen = self.perceptual.look(target, views)
            with torch.enable_grad():
                pixels = self._pixels(leaf[region], part, seed)
                if not torch.isfinite(pixels).all():
                    advice = "the VAE gave NaN or inf: [model] vae_dtype = 'float32' may help"
                    if not self.skips_nan:
                        raise FloatingPointError(advice)
                    # The other GPUs are in the middle of the same step. Said by any of them.
                    print(f'WARNING: [turbo] {advice}. The step is skipped.', flush=True)
                    return torch.tensor(float('nan'), device=predicted.device), torch.full_like(predicted, float('nan'))
                pixels = straight_clamp(pixels) if table['clamp_gradient'] else pixels.clamp(-1, 1)
                if mask is not None:
                    inside = self._mask(mask, region, predicted, pixels.shape[-2:])
                    # Nothing differs outside of it.
                    pixels = inside * pixels + (1 - inside) * target
                parts, total = self.perceptual.compare(pixels, seen, views)
                (total / len(pieces)).backward()
            for name, distance in parts.items():
                note(name, distance, 1)
            value += float(total.detach()) / len(pieces)
        gradient, difference = leaf.grad, predicted - clean
        inside = 1.0 if mask is None else self._latent_mask(mask, predicted, sample)
        error = (inside * difference.square()).mean()
        note('latent_mse', error, 1)
        if table['latent_mse_weight']:
            value += table['latent_mse_weight'] * float(error)
            gradient = gradient + table['latent_mse_weight'] * 2 * inside * difference / difference.numel()
        return torch.tensor(counts * value, device=gradient.device), counts * gradient

    @staticmethod
    def _latent_mask(mask, latents, sample):
        from torch.nn import functional as F
        mask = mask.reshape(1, 1, *mask.shape[-2:])
        if latents.ndim >= 4:
            mask = F.interpolate(mask, latents.shape[-2:], mode='area')
            return mask if latents.ndim == 4 else mask.unsqueeze(2)
        # [1, tokens, C]: row after row of the picture.
        side = (sample['width'] * sample['height'] / latents.shape[1]) ** 0.5
        return F.interpolate(mask, (round(sample['height'] / side), round(sample['width'] / side)), mode='area').reshape(1, -1, 1)

    @staticmethod
    def _mask(mask, region, latents, size):
        """The mask [1, H, W] of the picture at the size of the decoded piece, 1 where the loss counts."""
        from torch.nn import functional as F
        mask = mask.reshape(1, 1, *mask.shape[-2:])
        if latents.ndim >= 4:
            mask = F.interpolate(mask, latents.shape[-2:], mode='area')[(..., *region[-2:])]
        return F.interpolate(mask, size, mode='nearest-exact')
